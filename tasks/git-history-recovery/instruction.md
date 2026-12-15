The repository in `/workspace` recently lost the `feature/checksum` branch before it was merged into `main`.

Your task:
1. Investigate the git repository history (including deleted branches / reflog / dangling commits) to recover the original `checksum.py` implementation from `feature/checksum`.
2. Restore the recovered `checksum.py` into `/workspace/checksum.py` on `main`.
3. Write the recovered commit's full 40-character SHA to `/workspace/recovered_commit.txt`.
4. Verify that `checksum.py` imports and works cleanly.
