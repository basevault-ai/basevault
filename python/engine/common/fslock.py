"""
Cross-process advisory file lock (posix ``fcntl.flock``).

Extracted from ``files_manifest._file_lock`` once more persistent
``~/.basevault`` stores (sets membership, vault heads) needed the same
read-merge-write serialization across concurrent runner subprocesses.
The sweep harness runs many pipeline processes against shared
``~/.basevault`` state; an exclusive flock on a sibling ``.lock`` file
is what keeps their read-modify-write sequences from losing each
other's updates or racing on a ``.tmp`` rename.

Posix-only; BaseVault is mac/linux only.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path


@contextlib.contextmanager
def posix_file_lock(lock_path: Path):
    """Cross-process exclusive lock on `lock_path`.

    Held for the duration of the `with` block. The lock file is
    created if missing and is never deleted — `fcntl.flock` keys on
    the open file descriptor, so the same inode is reused across
    processes.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Open in create-no-truncate mode so two processes don't race on
    # an initial truncate.
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def lock_path_for(store_path: Path) -> Path:
    """Sibling `.lock` file, kept distinct from the store itself so
    `os.replace(tmp, store)` doesn't disturb an open lock fd."""
    return store_path.with_suffix(store_path.suffix + ".lock")
