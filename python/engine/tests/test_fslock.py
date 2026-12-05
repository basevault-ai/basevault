"""
Tests for the shared cross-process file lock.

The load-bearing property: N processes doing read-modify-write on a
shared file under `posix_file_lock` lose zero updates. That is exactly
the sweep-harness scenario the manifest / sets / heads stores face.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from engine.common.fslock import lock_path_for, posix_file_lock


def test_lock_creates_lockfile_and_releases(tmp_path):
    lock = tmp_path / "store.json.lock"
    with posix_file_lock(lock):
        assert lock.exists()
    # Re-acquirable after release (same process, sequential).
    with posix_file_lock(lock):
        pass


def test_lock_path_for_is_sibling_suffix(tmp_path):
    p = tmp_path / "store.json"
    assert lock_path_for(p) == tmp_path / "store.json.lock"


_INCREMENT_SNIPPET = """
import sys
from pathlib import Path
sys.path.insert(0, {src!r})
from engine.common.fslock import posix_file_lock, lock_path_for

target = Path({target!r})
for _ in range({rounds}):
    with posix_file_lock(lock_path_for(target)):
        n = int(target.read_text()) if target.exists() else 0
        target.write_text(str(n + 1))
"""


def test_no_lost_updates_across_processes(tmp_path):
    """4 processes x 25 increments on a shared counter file: without
    the flock two read-modify-write sequences interleave and updates
    vanish; with it the count is exact."""
    src = str(Path(__file__).resolve().parents[2])  # python/ dir on sys.path
    target = tmp_path / "counter.txt"
    snippet = _INCREMENT_SNIPPET.format(src=src, target=str(target), rounds=25)
    procs = [
        subprocess.Popen([sys.executable, "-c", snippet])
        for _ in range(4)
    ]
    for pr in procs:
        assert pr.wait(timeout=60) == 0
    assert int(target.read_text()) == 100
