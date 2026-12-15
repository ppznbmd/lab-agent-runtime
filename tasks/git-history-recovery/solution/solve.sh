#!/bin/sh
set -e
SHA=$(git reflog --format="%H %gs" | grep "Implement CRC-32" | head -n 1 | awk '{print $1}')
if [ -z "$SHA" ]; then
  SHA=$(git fsck --no-reflogs --unreachable 2>/dev/null | awk '/unreachable commit/ {print $3}' | head -n 1)
fi
git show "${SHA}:checksum.py" > /workspace/checksum.py
printf '%s\n' "$SHA" > /workspace/recovered_commit.txt
