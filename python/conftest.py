"""Root conftest for the whole ``python/`` test tree.

Self-homes every ``~/.basevault`` store root into a throwaway tmp dir BEFORE any
test module is collected. This runs at conftest-import time (not in a fixture)
on purpose: some test modules do ``from engine import runner`` at module top,
which resolves the store roots during collection — earlier than any
fixture could set it. The engine store resolvers fail loud when a non-app
process resolves a real store root with no override (see
``engine.common.store_roots``); pinning the roots here is what keeps the suite
(``agent`` defaults to ``experiment``) from either writing the developer's real
``~/.basevault`` or tripping that guard.

Subtrees with their own ``pytest.ini`` (``testing/eval/chat/``,
``testing/eval/phase/``, ``testing/integration/``) reroot pytest and so don't
load this file — each such rootdir's own conftest calls the same helper.
"""
from __future__ import annotations

from engine.common.store_roots import self_home_test_stores

self_home_test_stores()
