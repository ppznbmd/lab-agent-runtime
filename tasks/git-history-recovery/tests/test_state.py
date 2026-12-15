import importlib.util
import subprocess
import zlib
from pathlib import Path


def test_checksum_recovered_and_accurate() -> None:
    path = Path("/workspace/checksum.py")
    assert path.is_file(), "checksum.py is missing"

    spec = importlib.util.spec_from_file_location("checksum", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for payload in (b"", b"hello", b"terminal-bench-2026"):
        expected = f"CRC-{zlib.crc32(payload) & 0xFFFFFFFF:08x}"
        assert mod.compute_crc(payload) == expected


def test_recovered_commit_sha_is_valid() -> None:
    sha_file = Path("/workspace/recovered_commit.txt")
    assert sha_file.is_file(), "recovered_commit.txt is missing"
    sha = sha_file.read_text(encoding="utf-8").strip()
    assert len(sha) == 40
    proc = subprocess.run(
        ["git", "cat-file", "-t", sha],
        cwd="/workspace",
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "commit"
