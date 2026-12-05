"""App-layer llama.cpp-Metal embedding ``InferenceProvider`` (issue #519).

Serves ``nomic-embed-text`` (the v1.5 GGUF) in-process, replacing the
BYO-Ollama daemon for local embeddings — the last Ollama dependency on
the default local path. The wire identity and embedding space are
UNCHANGED: same model name in specs, same v1.5 vectors as Tinfoil's
hosted ``nomic-embed-text`` and the previous Ollama route, so nothing
stored ever re-embeds.

Call contract (mirrors the Ollama/Tinfoil embed branches): the kernel
batch data model is N user messages, one input string each → ONE
``LlmResponse`` whose payload is ``list[list[float]]``, vector[i] for
message[i]. Task prefixes ("search_document: " / "search_query: ") are
the CALLER's concern and pass through untouched, exactly as before.

The GGUF snapshot is fetched by the in-app downloader alongside every
local model (no inference-time auto-download); a missing snapshot fails
loudly with the in-app remedy, matching the MLX provider's pattern.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import override

from kernel.abstractions import Attestation, InferenceProvider, LlmCall, LlmResponse, LlmStatus
from kernel.enums import PhaseName

from engine.models import (
    EMBED_GGUF_FILE, EMBED_GGUF_REPO, EMBED_LOCAL_CONTEXT, mlx_model_dir,
)


class LlamaCppEmbedProvider(InferenceProvider):
    def __init__(self):
        self._llama = None
        self._guard = threading.Lock()
        # One llama.cpp context serves every local embed. Two lanes reach it
        # (pipeline embeddings on the shared lane, a chat turn's on the chat lane),
        # and a context is not safe to drive from two threads at once, so
        # calls into it take turns here.
        self._embed_lock = threading.Lock()
        self._injected_errors: dict[PhaseName, list[LlmStatus]] = defaultdict(list)

    def _get_llama(self):
        with self._guard:
            if self._llama is None:
                path = mlx_model_dir(EMBED_GGUF_REPO) / EMBED_GGUF_FILE
                if not path.exists():
                    raise FileNotFoundError(
                        f"Local embedder '{EMBED_GGUF_FILE}' is not downloaded. "
                        "Open Settings → Local model → Download to fetch it."
                    )
                from llama_cpp import Llama

                # Embedding-mode load: Metal offload, batch windows sized to
                # the context (non-causal encoders need the whole sequence in
                # one ubatch). The window is EMBED_LOCAL_CONTEXT (see there
                # for the TEE/local parity measurement).
                #
                # Flash attention: without it, llama.cpp reserves GPU memory
                # for the whole token-by-token attention matrix of a full
                # window, 3.5 GB at 8,192 tokens, held for the life of the
                # process. That is enough to push a photo read on the same
                # GPU out of memory. With it: 0.47 GB, a full window reads in
                # about half the time, and vectors move by float rounding
                # only (cosine to today's 0.999999 or closer), so vectors
                # already stored or cached stay usable alongside new ones:
                # only near-tied results can change order.
                self._llama = Llama(
                    model_path=str(path),
                    embedding=True,
                    n_ctx=EMBED_LOCAL_CONTEXT,
                    n_batch=EMBED_LOCAL_CONTEXT,
                    n_ubatch=EMBED_LOCAL_CONTEXT,
                    n_gpu_layers=-1,
                    flash_attn=True,
                    verbose=False,
                )
                # Deterministic Metal teardown: without an explicit close
                # before interpreter shutdown, ggml's exit-time destructors
                # race mlx's in the same process and abort a process whose
                # job already finished cleanly (measured: run completed,
                # DONE written, then SIGABRT in exit()). atexit runs before
                # native destructor teardown, sequencing the two stacks.
                import atexit

                atexit.register(self._close)
            return self._llama

    def _close(self) -> None:
        with self._guard:
            llama, self._llama = self._llama, None
        if llama is not None:
            try:
                llama.close()
            except Exception:
                pass  # teardown is best-effort; never mask the job result

    @override
    def name(self) -> str:
        return "llama.cpp (Metal) embeddings"

    @override
    def run(self, call: LlmCall, execution_env) -> LlmResponse:
        phase = execution_env.phase.name()
        if self._injected_errors[phase]:
            return LlmResponse.from_status(self._injected_errors[phase].pop(0), 0)
        t0 = time.monotonic()
        for m in call.messages:
            assert m["role"] == "user"
            assert isinstance(m["content"], str)
        inputs = [m["content"] for m in call.messages]
        llama = self._get_llama()
        # Count each input with the model's own tokenizer (the call embed()
        # makes) and reject one over the window with the standard
        # context-length error: the kernel treats it as sizing and the
        # embeddings stage shrinks and logs it. The stage's character budget
        # is only an estimate (dense scripts run ~1 char per token), and
        # llama.cpp must never cut an input silently.
        cm = getattr(execution_env, "cancellation_manager", None)
        with self._embed_lock:
            # A call can wait here behind another lane's batch; if its run
            # was stopped meanwhile, don't start native work for it.
            if cm is not None and (cm.aborted() or cm.is_skipped(call)):
                return LlmResponse.from_status(
                    LlmStatus.ABORTED, time.monotonic() - t0)
            for i, text in enumerate(inputs):
                n = len(llama.tokenize(text.encode("utf-8")))
                if n > EMBED_LOCAL_CONTEXT:
                    return LlmResponse(
                        None, None,
                        ValueError(
                            f"This model's maximum context length is "
                            f"{EMBED_LOCAL_CONTEXT} tokens; input {i} has {n} tokens."
                        ),
                        0, 0, 0, 0, None, time.monotonic() - t0,
                    )
            # llama-cpp-python returns one vector per input for list input.
            # normalize=True matches the L2-normalized vectors the Ollama and
            # Tinfoil nomic routes served — same space, byte-comparable stores.
            embs = llama.embed(inputs, normalize=True, truncate=False)
        payload = [list(e) for e in embs]
        duration = time.monotonic() - t0
        return LlmResponse(None, payload, None, 0, 0, 0, 0, None, duration)

    @override
    def inject_errors(self, phase: PhaseName, errors: list[LlmStatus]) -> None:
        self._injected_errors[phase] += errors

    @override
    def attestations(self, models) -> list[Attestation]:
        return []  # local, non-trust-critical — same stance as MLX/Ollama
