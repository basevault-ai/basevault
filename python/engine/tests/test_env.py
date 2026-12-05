"""Pins for ``engine.env.build_env`` — THE job-agnostic env.

Binary contracts only: every LLM phase registered (any job can run on
the env), the phase-aware cache attached by default, and — the chat
privacy line — ``caching=False`` attaching NO cache hook, so nothing
chat-derived can be written to the disk cache (the sidecar side is
pinned in ``test_chatbot.py::test_chat_turns_request_no_cache``).
"""
from __future__ import annotations

from kernel.enums import PhaseName

from engine.env import build_env
from engine.llm_cache import KernelDiskCache
from engine.models import Mode


def test_every_llm_phase_is_registered():
    env = build_env(Mode.TEE)
    for pn in PhaseName:
        if pn.does_llm_call():
            assert pn in env._execution_specs, f"{pn} missing from build_env"


def test_default_env_attaches_phase_aware_cache():
    env = build_env(Mode.TEE)
    assert isinstance(env._caching_hook, KernelDiskCache)


def test_caching_off_attaches_no_cache_hook():
    # The chat privacy pin: caching=False must mean NO cache hook at all
    # — chat turns and query embeds write nothing to the disk cache.
    env = build_env(Mode.TEE, caching=False)
    assert env._caching_hook is None
