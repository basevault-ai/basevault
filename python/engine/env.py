"""THE execution environment, composed for the process roots.

``build_env`` is job-agnostic: EVERY known phase's resolved model spec
+ per-phase reasoning is registered, so any job can run on the env it
returns (the coming single-process consolidation runs all jobs in one
process with one environment). Only composition roots build it — the
runner injects it via ``StageRunContext.make_env``, the sidecar builds
it per chat turn; nothing below them constructs or selects an env
(enforced by ``engine/tests/test_layering.py``).

``engine.models`` stays the spec registry (what runs where);
this module composes registry + hooks + cache into the one env.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from engine.models import (
    Mode,
    chat_spec_for_mode,
    embedding_spec_for_mode,
    spec_for_stage,
    vision_spec_for_mode,
    _read_config,
    _stage_key_for_phase,
    _stage_reasoning,
)

if TYPE_CHECKING:
    from kernel.execution_env import ExecutionEnv


def build_env(
    mode: Mode,
    session_id: str | None = None,
    payload_sink=None,
    failure_payload_sink=None,
    extra_hooks=None,
    caching: bool = True,
    log_state=None,
    run_dir=None,
    resumed: bool = False,
    chat: bool = False,
) -> "ExecutionEnv":
    """One ``KernelTelemetryHook`` (so per-call ``llm-calls.jsonl``
    records are reproduced) and one phase-aware disk cache
    (``caching=False`` registers none — the chat runner's privacy line:
    nothing chat-derived touches the disk cache). Reasoning is a
    per-model/per-stage property resolved inside the loop (whitelist AND
    config; chat from the chatbot config), never a builder argument.

    ``payload_sink`` defaults to ``llm_log._stamp_full_io`` so the
    dev-tab payload view works. ``extra_hooks`` attaches the runner's
    live-progress hook.

    ``log_state`` is the run-scoped ``llm_log.LlmLogState`` the telemetry
    hook (and the default sinks) writes to — the runner passes its per-run
    state so concurrent runs never cross-write records (#1043). ``None``
    keeps the module-global state (chat sidecar, eval harnesses).

    ``run_dir`` records, for that run, the model and reasoning setting each
    pipeline stage is registered with here (``engine.produced_by``): the
    provenance a carry compares against is exactly what runs. ``resumed``
    says the run already has output from an earlier cycle.

    ``chat`` marks the env that serves chat turns: its embeddings (lookup
    query vectors, the answered turn's ingest) take the chat lane
    rather than queuing behind pipeline calls (``embedding_spec_for_mode``).
    Pipeline and ingestion envs leave it off."""
    from kernel.enums import PhaseName
    from kernel.execution_env import ExecutionEnv

    from engine.common.repeat_guard import StreamGuardHook
    from engine.llm_log import KernelTelemetryHook
    from engine.llm_cache import KernelDiskCache

    if payload_sink is None:
        from functools import partial

        from engine.llm_log import _stamp_full_io
        payload_sink = partial(_stamp_full_io, state=log_state)
        # Pipeline default path (chat passes its own payload_sink + handles
        # failures via _capture_payload): always-on failed-prompt capture so a
        # from_status failure leaves its prompt in llm-payloads.jsonl.
        if failure_payload_sink is None:
            from engine.llm_log import _log_call_failure_payload
            failure_payload_sink = partial(
                _log_call_failure_payload, state=log_state)

    env = ExecutionEnv()
    routing: dict[str, list[dict]] = {}
    for pn in PhaseName:
        if not pn.does_llm_call():
            continue  # deterministic phases need no spec registration
        if pn == PhaseName.INGESTION_VISION:
            spec = vision_spec_for_mode(mode)
        elif pn == PhaseName.EMBEDDINGS:
            spec = embedding_spec_for_mode(mode, chat=chat)
        elif pn == PhaseName.CHAT:
            spec = chat_spec_for_mode(mode)
        else:
            spec = spec_for_stage(pn, mode)

        if pn == PhaseName.CHAT:
            # Chat reasoning comes from the chatbot config (default OFF),
            # NOT the per-stage reasoning map — same source as the chat
            # model.
            from engine.chatbot import resolve_chatbot_from_config
            thinking = bool(
                resolve_chatbot_from_config(_read_config()).get("reasoning")
            )
        else:
            thinking = _stage_reasoning(_stage_key_for_phase(pn), mode)
        env.register_spec(pn, spec, spec, thinking)
        if pn not in (PhaseName.CHAT, PhaseName.EMBEDDINGS,
                      PhaseName.INGESTION_VISION):
            routing.setdefault(_stage_key_for_phase(pn), []).append(
                {"model": spec.model(), "reasoning": thinking})
    if run_dir is not None:
        from engine import produced_by
        produced_by.record_cycle(run_dir, routing, resumed=resumed)
    # Before telemetry, so a stopped attempt is recorded as stopped.
    env.register_llm_hook(StreamGuardHook())
    env.register_llm_hook(
        KernelTelemetryHook(
            session_id=session_id, payload_sink=payload_sink,
            failure_payload_sink=failure_payload_sink, mode=mode,
            log_state=log_state,
        )
    )
    for hook in extra_hooks or []:
        env.register_llm_hook(hook)
    if caching:
        # Phase-aware: one hook spans every stage — saves bucket by the
        # calling phase, loads scan the stage buckets.
        env.register_caching_hook(KernelDiskCache())
    return env
