"""Provider-neutral LLM interface with OpenAI-compatible and fake implementations."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import httpx

from .types import Message, ModelResponse, ToolCall, ToolSpec, Usage


class LLMProvider(Protocol):
    name: str
    model: str

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> ModelResponse: ...


@dataclass(frozen=True)
class ProviderPreset:
    base_url: str
    default_model: str
    api_key_env: str | None


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "deepseek": ProviderPreset(
        base_url="https://api.deepseek.com",
        default_model="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
    ),
    "openai": ProviderPreset(
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
    ),
    "openrouter": ProviderPreset(
        base_url="https://openrouter.ai/api/v1",
        default_model="deepseek/deepseek-chat",
        api_key_env="OPENROUTER_API_KEY",
    ),
    "ollama": ProviderPreset(
        base_url="http://localhost:11434/v1",
        default_model="qwen2.5:7b",
        api_key_env=None,
    ),
}


def _read_dotenv_value(path: Path, key: str) -> str | None:
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return None


def resolve_api_key(env_name: str) -> str:
    if val := os.environ.get(env_name):
        return val
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
        Path.home() / "projects" / ".env",
    ]
    for path in candidates:
        if val := _read_dotenv_value(path, env_name):
            return val
    raise RuntimeError(
        f"Missing API key: set environment variable {env_name} or add it to .env"
    )


def _serialize_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "tool":
            for tr in msg.tool_results:
                serialized.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.call_id,
                        "content": tr.output,
                    }
                )
        elif msg.role == "assistant" and msg.tool_calls:
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments
                            if tc.raw_arguments
                            else json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            if msg.reasoning_content:
                entry["reasoning_content"] = msg.reasoning_content
            serialized.append(entry)
        else:
            serialized.append({"role": msg.role, "content": msg.content})
    return serialized


def _serialize_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def _parse_usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    details = raw.get("prompt_tokens_details") or {}
    cached = raw.get("prompt_cache_hit_tokens")
    if cached is None:
        cached = details.get("cached_tokens", 0)
    return Usage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        total_tokens=int(raw.get("total_tokens") or 0),
        cached_tokens=int(cached or 0),
    )


def _parse_tool_call(call_id: str, name: str, raw_args: Any) -> ToolCall:
    if raw_args is None or raw_args == "":
        raw_args_str = "{}"
        args: dict[str, Any] = {}
        parse_error: str | None = None
    elif isinstance(raw_args, str):
        raw_args_str = raw_args
        try:
            decoded = json.loads(raw_args)
            if isinstance(decoded, dict):
                args = decoded
                parse_error = None
            else:
                args = {}
                parse_error = (
                    f"Expected JSON object for arguments, got {type(decoded).__name__}."
                )
        except json.JSONDecodeError as exc:
            args = {}
            parse_error = f"Malformed JSON arguments: {exc}"
    elif isinstance(raw_args, dict):
        raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        args = dict(raw_args)
        parse_error = None
    else:
        raw_args_str = str(raw_args)
        args = {}
        parse_error = f"Unexpected arguments type: {type(raw_args).__name__}."

    return ToolCall(
        id=call_id,
        name=name,
        arguments=args,
        raw_arguments=raw_args_str,
        parse_error=parse_error,
    )


class OpenAICompatibleProvider:
    """Adapter for any OpenAI-compatible Chat Completions endpoint with connection pooling and SSE streaming."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120.0,
        temperature: float | None = 0.0,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        stream: bool = False,
        on_delta: Callable[[str, str], None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.stream = stream
        self.on_delta = on_delta
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._client_loop_id: int | None = None

    def _get_client(self) -> httpx.AsyncClient:
        loop_id = id(asyncio.get_running_loop())
        if (
            self._client is None
            or self._client.is_closed
            or self._client_loop_id != loop_id
        ):
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                transport=self._transport,
            )
            self._client_loop_id = loop_id
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop_id = None

    async def __aenter__(self) -> OpenAICompatibleProvider:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def _complete_streaming(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> ModelResponse:
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        stream_payload["stream_options"] = {"include_usage": True}

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, str]] = {}
        finish_reason = ""
        model_name = self.model
        usage = Usage()

        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=stream_payload,
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue

                if chunk.get("model"):
                    model_name = chunk["model"]
                if chunk.get("usage"):
                    usage = _parse_usage(chunk["usage"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                delta = choice.get("delta") or {}
                reasoning_chunk = delta.get("reasoning_content")
                if reasoning_chunk:
                    reasoning_parts.append(reasoning_chunk)
                    if self.on_delta is not None:
                        self.on_delta("reasoning", reasoning_chunk)

                content_chunk = delta.get("content")
                if content_chunk:
                    content_parts.append(content_chunk)
                    if self.on_delta is not None:
                        self.on_delta("content", content_chunk)

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    entry = tool_call_acc.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc_delta.get("id"):
                        entry["id"] = tc_delta["id"]
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]

        parsed_calls = [
            _parse_tool_call(entry["id"], entry["name"], entry["arguments"])
            for _, entry in sorted(tool_call_acc.items())
        ]
        return ModelResponse(
            content="".join(content_parts),
            tool_calls=tuple(parsed_calls),
            usage=usage,
            finish_reason=finish_reason,
            model=model_name,
            reasoning_content="".join(reasoning_parts),
        )

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _serialize_messages(messages),
        }
        if tools:
            payload["tools"] = _serialize_tools(tools)
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.thinking is not None:
            payload["thinking"] = {"type": "enabled" if self.thinking else "disabled"}
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        client = self._get_client()
        if self.stream:
            return await self._complete_streaming(client, headers, payload)

        resp = await client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()

        choice = body["choices"][0]
        msg = choice["message"]
        parsed_calls = [
            _parse_tool_call(
                tc.get("id", ""),
                (tc.get("function") or {}).get("name", ""),
                (tc.get("function") or {}).get("arguments"),
            )
            for tc in (msg.get("tool_calls") or [])
        ]

        return ModelResponse(
            content=msg.get("content") or "",
            tool_calls=tuple(parsed_calls),
            usage=_parse_usage(body.get("usage")),
            finish_reason=choice.get("finish_reason") or "",
            model=body.get("model") or self.model,
            reasoning_content=msg.get("reasoning_content") or "",
        )


def create_provider(
    provider_name: str = "deepseek",
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    timeout: float = 120.0,
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
    stream: bool = False,
    on_delta: Callable[[str, str], None] | None = None,
) -> OpenAICompatibleProvider:
    preset = PROVIDER_PRESETS.get(provider_name)
    resolved_base_url = base_url or (preset.base_url if preset else None)
    if not resolved_base_url:
        raise ValueError(
            f"Unknown provider '{provider_name}'. Known presets: {', '.join(PROVIDER_PRESETS)}. "
            "Or pass --base-url explicitly."
        )
    resolved_model = model or (preset.default_model if preset else None)
    if not resolved_model:
        raise ValueError(f"Model must be provided for custom provider '{provider_name}'.")

    resolved_key = api_key or ""
    if not resolved_key:
        env_var = api_key_env or (preset.api_key_env if preset else None)
        if env_var:
            resolved_key = resolve_api_key(env_var)

    return OpenAICompatibleProvider(
        name=provider_name,
        base_url=resolved_base_url,
        model=resolved_model,
        api_key=resolved_key,
        timeout=timeout,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        stream=stream,
        on_delta=on_delta,
    )


class FakeProvider:
    """Deterministic provider for unit tests and scripted failure scenarios."""

    def __init__(
        self,
        responses: Sequence[ModelResponse]
        | Callable[[Sequence[Message], Sequence[ToolSpec]], ModelResponse],
        name: str = "fake",
        model: str = "fake-model",
    ):
        self.name = name
        self.model = model
        self._responses = responses
        self._index = 0
        self.recorded_calls: list[list[Message]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        self.recorded_calls.append(list(messages))
        if callable(self._responses):
            return self._responses(messages, tools)
        if self._index >= len(self._responses):
            raise RuntimeError(
                f"FakeProvider exhausted after {self._index} calls"
            )
        resp = self._responses[self._index]
        self._index += 1
        return resp
