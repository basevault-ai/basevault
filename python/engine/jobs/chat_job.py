"""
Chat-turn job — one kernel ``Job`` per chat turn. Chat is the second
job shape the kernel names ("a job can be either a pipeline or a single
chat turn"): it composes the single looping ``ChatPhase`` (the multi-hop
ReAct loop lives inside the phase; see ``engine/phases/chat.py``). The
sidecar is the composition root invoking it per turn — it also builds
the env (``engine.env.build_env``, job-agnostic) and passes it in.

The turn's dense-KNN query embed is NOT a separate job: it's the chat
job's own EMBEDDINGS work — ``bind_query_embed`` injects an embed step
into the ``TurnContext`` that runs ``EmbeddingsPhase`` as a step of THIS
job under the turn's env (same job identity in the call ids, same
persistence policy).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import override

from kernel.abstractions import PhaseResult
from kernel.enums import JobName, PhaseName
from kernel.execution_env import ExecutionEnv

from engine.jobs.base import ComposedJob, P_CHAT
from engine.phases.chat import ChatPhase
from engine.phases.embeddings import EmbeddingsPhase


@dataclass(frozen=True)
class _QueryText:
    """Minimal record-shape wrapper so a raw query string can ride the
    batched ``EmbeddingsPhase`` path, which reads ``.text`` off each record."""
    text: str


class ChatJob(ComposedJob):
    def __init__(self, ctx, mode):
        super().__init__()
        self._ctx = ctx
        self._mode = mode

    @override
    def name(self) -> JobName:
        return JobName.CHAT

    @override
    def priority(self) -> int:
        # A person is waiting on the tokens — the one interactive band.
        return P_CHAT

    @override
    def phase_specs(self) -> list[tuple[PhaseName, type]]:
        return [(PhaseName.CHAT, ChatPhase)]

    def initial_input(self) -> PhaseResult:
        return PhaseResult({"ctx": self._ctx, "mode": self._mode})

    def bind_query_embed(self, env: ExecutionEnv):
        """Build the turn's query-embed step — the EMBEDDINGS phase run
        as a step of THIS job under the turn's env — inject it into the
        ``TurnContext``, and return it (harnesses drive it directly).
        Fails loud (``KeyError``) if the kernel drops a vector rather
        than silently misaligning the caller's positional query↔vector
        mapping."""
        job = self

        def embed_texts(texts: list[str]) -> list[list[float]]:
            if not texts:
                return []
            phase = EmbeddingsPhase(job)
            result = phase.run(
                PhaseResult({"embed_records": [_QueryText(t) for t in texts]}),
                env, job.cancellation_manager,
            )
            by_text = {r.text: v for r, v in result.data["pairs"]}
            return [by_text[t] for t in texts]

        if self._ctx is not None:
            self._ctx = replace(self._ctx, embed_texts=embed_texts)
        return embed_texts
