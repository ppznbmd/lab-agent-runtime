FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir pytest

WORKDIR /workspace

RUN git init -b main \
    && git config user.email "dev@example.com" \
    && git config user.name "Dev" \
    && printf 'def compute_crc(data: bytes) -> str:\n    raise NotImplementedError("TODO")\n' > checksum.py \
    && git add checksum.py \
    && git commit -m "Initial stub for checksum" \
    && git checkout -b feature/checksum \
    && printf 'import zlib\n\ndef compute_crc(data: bytes) -> str:\n    value = zlib.crc32(data) & 0xFFFFFFFF\n    return f"CRC-{value:08x}"\n' > checksum.py \
    && git add checksum.py \
    && git commit -m "Implement CRC-32 checksum helper" \
    && git checkout main \
    && git branch -D feature/checksum
