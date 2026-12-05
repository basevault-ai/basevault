"""The fast tier is pytest's default wherever it is started.

Live tests (``integration``: real LLMs, real models, real data; ``eval``:
eval runs) are opt-in with ``-m``. The default that leaves them out lives in
the repo-root pyproject, and pytest only reads the NEAREST config file: a
``pytest.ini`` below the root without the same default made any run aimed at
its folder (one test file, say) load real models and call real APIs. So each
case starts pytest the way a person would — from a folder with its own config
or from the root — aims it at a file of live tests only, and checks the
default selects none of them while ``-m`` still does.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PY = REPO / "python"
try:
    import xdist  # noqa: F401 — only whether the plugin is installed
    XDIST = True
except ImportError:
    XDIST = False

# (folder pytest starts in, a file there holding only live tests, its tier)
STARTS = [
    (REPO, "python/engine/tests/test_chat_lane_integration.py", "integration"),
    (PY, "engine/tests/test_chat_lane_integration.py", "integration"),
    (PY / "engine", "tests/test_chat_lane_integration.py", "integration"),
    (PY / "engine" / "phases", "tests/test_splitter_corpora.py", "integration"),
    (PY / "testing" / "eval" / "chat", "tests/test_chatbot_eval_e2e.py", "eval"),
    (PY / "testing" / "eval" / "phase", "tests/test_global_regression.py", "eval"),
    (PY / "testing" / "integration", "test_content_extractor.py", "integration"),
]


def _collected(cwd: Path, target: str, *args: str) -> list[str]:
    # -n 0: the tier configs ask for xdist workers; collecting needs none.
    workers = ["-n", "0"] if XDIST else []
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q",
           "-p", "no:cacheprovider", *workers, *args, target]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                       env=os.environ.copy(), timeout=120)
    assert r.returncode in (0, 5), r.stdout + r.stderr  # 5 = nothing selected
    return [ln for ln in r.stdout.splitlines() if "::" in ln]


def _own_addopts(cwd: Path) -> str:
    ini = cwd / "pytest.ini"
    return ini.read_text() if ini.is_file() else ""


@pytest.mark.parametrize("cwd,target,tier", STARTS,
                         ids=["repo" if c == REPO else str(c.relative_to(REPO)) for c, _, _ in STARTS])
def test_live_tests_run_only_when_asked_for(cwd, target, tier):
    if not XDIST and "-n auto" in _own_addopts(cwd):
        pytest.skip(f"{cwd.name}/pytest.ini runs with -n auto; pytest-xdist is not installed")
    assert _collected(cwd, target) == [], f"pytest from {cwd} selects live tests by default"
    assert _collected(cwd, target, "-m", tier), f"-m {tier} from {cwd} selects nothing"
