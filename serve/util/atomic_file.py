"""Create a sibling temporary file for atomic replacement without Windows mkstemp spin.

Python's `tempfile.mkstemp` retries `PermissionError` up to `TMP_MAX` (2^31 - 1 on Windows)
whenever `os.access(dir, os.W_OK)` returns True, assuming a same-named directory collided.
On Windows `os.access(..., W_OK)` only checks the DOS read-only attribute and ignores NTFS
deny ACLs, Controlled Folder Access, and sandbox write restrictions — turning a single denied
write (such as saving `totals.json` under `status_lock` before `[DONE]`) into an effective hang.
"""
from __future__ import annotations

import errno
import os
import secrets

_FLAGS = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0)
_MAX_ATTEMPTS = 16


def create_temp_file(
    directory: str | os.PathLike[str],
    *,
    prefix: str = "tmp",
    suffix: str = ".tmp",
) -> tuple[int, str]:
    """Create and open an exclusive temporary file in `directory`, failing fast on `PermissionError`."""
    base = os.path.abspath(os.fspath(directory))
    pid = os.getpid()
    for _ in range(_MAX_ATTEMPTS):
        tmp = os.path.join(base, f"{prefix}{pid}-{secrets.token_hex(6)}{suffix}")
        try:
            fd = os.open(tmp, _FLAGS, 0o600)
        except FileExistsError:
            continue
        return fd, tmp
    raise FileExistsError(errno.EEXIST, "No usable temporary file name found", base)
