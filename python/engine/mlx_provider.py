"""App-layer MLX ``InferenceProvider`` for the kernel (issue #912),
served by mlx-vlm.

MLX is the bundled local backend: an in-process model on the user's own
GPU, non-trust-critical (no attestation), so it lives in ``pipeline``
rather than ``kernel/``. It mirrors the kernel's provider shape
(return an ``LlmResponse``; ``finish_reason == "length"`` → ``CAP_HIT``;
``status=None`` on the happy path so ``RetryPolicy.compute_status``
derives the rest), translated to ``mlx_vlm.stream_generate``.

mlx-vlm keeps the model's vision tower resident, so ONE loaded model
serves both text stages and vision (INGESTION) — multimodal content
parts are accepted here, not routed to a second backend. When a
catalog model's MTP drafter snapshot is downloaded alongside it, text
generation runs speculative decoding: lossless at the greedy local
default, measured +71% decode on the ship model. A missing drafter is
the normal pre-download state and simply means plain decoding; a
present-but-unloadable one fails loudly with the in-app remedy.

Prefill caching (CHAT only): the static system+tools preamble (thousands
of tokens on the agentic chat path) is otherwise re-prefilled on every
call. A per-conversation ``PromptCacheState`` reuses the longest common
prefix from the previous chat call (the preamble + carried history) and
prefills only the diverging suffix — see ``_build_chat_prefix_cache`` and
the CHAT-only gate in ``_start``. On Qwen3.5, whose linear-attention layers
mlx-vlm cannot cut back, chat restarts only from points it saved instead
(``_ChatReuse``). Stage calls stay on the cold path so pipeline/eval output
is byte-unchanged.

Concurrency: chat happens DURING pipeline runs and must not wait for
a multi-minute stage call — so instead of serializing callers behind a
module lock, a single generation-owner thread advances every live
generation token-by-token and gives CHAT strict priority: stage and
vision generations simply stay suspended at their last token while a
chat turn decodes, then resume. (Interleaved generators on one shared
model are exact — verified byte-identical against sequential runs.)
The owner thread is also the only thread that touches mlx, which
removes any cross-thread Metal question.

Stream chunks reach ``call.stream_handler`` through a dedicated
dispatch thread behind a bounded drop-on-full queue: a wedged consumer
(a dev-reloaded UI channel, a full stdout pipe) costs live-telemetry
chunks, never generation — the response payload is assembled on the
owner thread and is always complete. This is load-bearing: a blocked
in-handler write while the old module lock was held is exactly how a
concurrent chat + ingest run wedged the whole local backend.
"""
from __future__ import annotations

import base64
import os
import queue
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import override

from kernel.abstractions import Attestation, InferenceProvider, LlmCall, LlmResponse, LlmStatus
from kernel.enums import PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.common.repeat_guard import stop_status
from engine.models import drafter_for_model, mlx_model_dir

_chip_supports_mtp: bool | None = None


def _mtp_supported_chip() -> bool:
    """Speculative decoding pays only where verify-batch compute is cheap
    relative to decode. Measured across the bench rig: M4-class gains
    +65-80%; M1-class LOSES 5-13% on every model (compute-bound verify).
    Gate the drafter off on M1-family chips."""
    global _chip_supports_mtp
    if _chip_supports_mtp is None:
        import subprocess

        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip().lower()
        except Exception:
            brand = ""
        _chip_supports_mtp = "apple m1" not in brand
    return _chip_supports_mtp


def _split_multimodal(messages: list) -> tuple[list, list[bytes]]:
    """Split OpenAI-style messages into text-only messages + raw image
    bytes. Text content passes through. Multimodal content (a content-part
    LIST — ``[{type:text}, {type:image_url, image_url:{url:data:…}}]``) is
    flattened: text parts join into ``content`` and each ``image_url`` data
    URL is decoded (mirrors ``OllamaProvider``'s split, but mlx-vlm takes
    images as separate inputs to ``stream_generate``)."""
    out = []
    images: list[bytes] = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
            continue
        texts: list[str] = []
        for part in content:
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                b64 = url.split(",", 1)[-1] if url.startswith("data:") else url
                images.append(base64.b64decode(b64))
        out.append({"role": m["role"], "content": " ".join(texts)})
    return out, images


# ── Stream dispatch (bounded, drop-on-full) ──────────────────────────────────
# One daemon thread drains (handler, piece) pairs for every call. put_nowait
# + drop keeps the generation loop unblockable by any consumer; payload
# correctness never depends on this path.

_dispatch_q: "queue.Queue[tuple]" = queue.Queue(maxsize=2048)
_dispatch_guard = threading.Lock()
_dispatch_thread: threading.Thread | None = None


def _dispatch_loop():
    while True:
        handler, piece = _dispatch_q.get()
        if handler is None:  # flush sentinel: everything queued before it
            piece.set()      # for this call has been dispatched (FIFO)
            continue
        try:
            handler(piece)
        except Exception:
            pass  # streaming/telemetry is best-effort by contract


def _ensure_dispatcher():
    global _dispatch_thread
    with _dispatch_guard:
        if _dispatch_thread is None or not _dispatch_thread.is_alive():
            _dispatch_thread = threading.Thread(
                target=_dispatch_loop, name="mlx-stream-dispatch", daemon=True
            )
            _dispatch_thread.start()


def _offer_chunk(handler, piece: str) -> None:
    try:
        _dispatch_q.put_nowait((handler, piece))
    except queue.Full:
        pass  # drop live chunks rather than ever stalling generation


def _release_mlx_memory() -> None:
    """Drop mlx's buffer caches after a model unload so the old weights'
    unified memory actually returns to the system before the next load.
    Best-effort across mlx versions."""
    import gc

    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


# ── Prefill caching (chat prefix KV reuse) ───────────────────────────────────
# The static system+tools preamble (thousands of tokens for the agentic chat
# path) is IDENTICAL across every turn, yet a bare stream_generate re-prefills
# it from scratch each time — measured ~7-12s of TTFT on a ~4k-token prompt.
#
# The reuse mechanism is mlx-vlm's ``PromptCacheState``: it keeps the previous
# call's tokens + KV cache and, on the next call, reuses the longest COMMON
# PREFIX — prefilling only the diverging suffix. That is what the real chat
# shape needs: consecutive turns share the static preamble (and any carried
# history) but differ in the per-turn user/CONTEXT tail, which sits AFTER the
# preamble. (mlx-vlm's Chat class threads exactly this per conversation.)
#
# Why not the Automatic Prefix Cache (APC): the shipped local models
# (gemma-4-*, Qwen3.5-9B) expose APC in "exact" mode — a WHOLE-prefix snapshot
# that only warms on an identical or strictly-extending prompt, not on a
# shared-preamble/different-suffix pair. Measured on the real chat shape
# (99% shared preamble, differing CONTEXT tail): APC-exact reused 0 tokens
# (6.6s, == cold) while PromptCacheState reused the full preamble (0.28s, 24x).
# Block-mode APC would do partial-prefix reuse, but these models' hybrid cache
# layout doesn't support it, so PromptCacheState is the mechanism that works.
#
# Concurrency (see #1055): only the generation-owner thread ever calls into
# mlx, so cache access is single-threaded. But a PromptCacheState is MUTATED
# in place (its cache is trimmed to the common prefix, then extended during
# decode), so it must never be shared by two live generations at once. The
# owner interleaves generations, so exactly ONE chat generation at a time may
# use the shared per-session state; a second concurrent chat generation is
# handed no state and simply prefills cold (correct, just not warmed). See the
# ``_chat_prefix_busy`` guard in ``_start``/``_finish``.


def _build_chat_prefix_cache(model_id: str | None = None, model=None):
    """A per-model chat reuse state, or ``None``: ``_ChatReuse`` on the
    models whose cache mlx-vlm cannot cut back exactly (see there), else
    mlx-vlm's ``PromptCacheState``.

    On by default; ``PREFILL_CACHE=0`` disables it (the cache-off parity A/B
    leg). Returns ``None`` on any import failure — generation then falls back
    to plain (cold) prefill."""
    if os.environ.get("PREFILL_CACHE", "1") in ("0", "false", "False", "no"):
        return None
    if model_id in _PIECE_READ_MODELS and hasattr(model, "language_model"):
        return _ChatReuse()
    try:
        from mlx_vlm import PromptCacheState

        return PromptCacheState()
    except Exception:
        return None


# ── Reading a stage prompt in pieces ─────────────────────────────────────────
# mlx-vlm reads a whole prompt inside ONE step of its generator (its own
# 2,048-token chunks run back to back), and the owner can only switch
# requests between steps — so a chat that arrived during a long read waited
# for all of it (~36 s for a 7.7k-token prompt on the 16 GB tier, ~3 min for
# a phone photo). For a stage call the owner reads the prompt itself
# instead, one piece per owner step, and serves any waiting chat between
# pieces.
#
# The pieces are mlx-vlm's own chunk loop (``generate_step``'s chunked
# prefill: the same calls on the same cache). After the last piece,
# ``stream_generate`` takes over through a ``PromptCacheState`` holding
# everything but the final token, so it reads just that token — what its own
# chunked read does last — and decodes as before. Pieces are used only where
# mlx-vlm itself would read this prompt in chunks (its own policy, which
# depends on the model and drafter); every other read keeps the one-step
# path.
#
# Text reads 512 tokens a piece: measured on the shipped 16 GB model, the
# same output bytes as 2,048, the same total read time, and a worst chat
# wait of ~2.5 s instead of ~9.5 s.
#
# A photo's read is mostly its image encoding (~115 s of ~175 s for a 12 MP
# photo), one call over every patch. On Qwen3.5 the owner runs the vision
# tower one layer per step instead (~4.3 s a layer at 12 MP; measured to give
# the identical encoding) and hands the result to the model's own embedding
# step. The text after it reads in mlx-vlm's own 2,048-token pieces: at 512
# a photo's description is not the same as today's, unlike text.
_READ_PIECE_TOKENS = 512
_PHOTO_READ_PIECE_TOKENS = 2048
# Measured only on this model (the 16 GB tier): identical output read in
# pieces, text and photo, and its vision tower splits by layer. Every other
# model keeps mlx-vlm's one-step read until it is measured the same way.
_PIECE_READ_MODELS = frozenset({"mlx-community/Qwen3.5-9B-4bit"})
_PIECE_DONE = SimpleNamespace(
    text="", prompt_tokens=None, generation_tokens=None, finish_reason=None
)


def _add_special_tokens(model, processor) -> bool:
    """Mirror of ``stream_generate``'s own rule, so the ids read in pieces
    are the ids it would have read."""
    if model.config.model_type in ["gemma3", "gemma3n", "gemma4", "gemma4_unified"]:
        return getattr(processor, "chat_template", None) is None
    return True


# A full-size photo's vision steps came close to the 16 GB machine's limit
# (measured at 12 MP: the system swapped in the first step, and a warm engine
# host aborted with Metal "Insufficient Memory"). Two things added to the
# attention's own peak: the patch embedding and the position interpolation
# (about 1 GB each) were evaluated in the same step as the first layer, and
# MLX kept the buffers a step freed in its cache (2.4 GB after the first
# layer's attention) instead of handing them back. So each runs as its own
# step, and within a vision step the cache is held to this limit (0: freed
# buffers go straight back). The text pieces read after the encoding are held
# to it too: there, under MLX's default limit, the cache grew through each
# 2,048-token piece (to 2.4 GB in the last) until the piece's own clear, at
# the photo read's lowest free memory. The previous limit is back before a
# step yields, so a chat cutting in between steps runs with the normal cache.
_PHOTO_CACHE_LIMIT_BYTES = 0


@contextmanager
def _read_step(model, photo: bool):
    """One evaluated step of a read: on the generation stream, under the
    wired-memory limit ``stream_generate`` sets for a read. A photo read's
    step also runs under the photo cache limit, with MLX's previous limit
    restored and its cache emptied on the way out."""
    import mlx.core as mx
    from mlx_vlm.generate.common import generation_stream, wired_limit

    previous = mx.set_cache_limit(_PHOTO_CACHE_LIMIT_BYTES) if photo else None
    try:
        with wired_limit(model, [generation_stream]), mx.stream(generation_stream):
            yield
    finally:
        if photo:
            mx.set_cache_limit(previous)
            mx.clear_cache()


def _encode_image_in_layers(model, pixel_values, grid_thw):
    """The vision tower's forward pass (mlx-vlm's Qwen3-VL ``VisionModel``)
    run as separate steps, yielding ``_PIECE_DONE`` after each: the patch
    embedding, the position interpolation, then one step per layer; returns
    the merged image features. Its deepstack outputs are left out: Qwen3.5's
    embedding step discards them."""
    import mlx.core as mx

    vt = model.vision_tower
    with _read_step(model, photo=True):
        patches = vt.patch_embed(pixel_values)
        mx.eval(patches)
    yield _PIECE_DONE
    with _read_step(model, photo=True):
        positions = vt.fast_pos_embed_interpolate(grid_thw)
        mx.eval(positions)
    yield _PIECE_DONE
    with _read_step(model, photo=True):
        n = patches.shape[0]
        h = (patches + positions).reshape(n, -1)
        del patches, positions
        rot = vt.rot_pos_emb(grid_thw).reshape(n, -1)
        cu = mx.concatenate([
            mx.repeat(grid_thw[i, 1] * grid_thw[i, 2], grid_thw[i, 0])
            for i in range(grid_thw.shape[0])
        ])
        cu = mx.pad(mx.cumsum(cu.astype(mx.int32), axis=0), (1, 0),
                    mode="constant", constant_values=0)
        mx.eval(h, rot, cu)
    for blk in vt.blocks:
        with _read_step(model, photo=True):
            h = blk(h, cu_seqlens=cu, rotary_pos_emb=rot)
            mx.eval(h)
        yield _PIECE_DONE
    with _read_step(model, photo=True):
        features = vt.merger(h)
        mx.eval(features)
    return features


def _read_in_pieces(model, processor, prompt: str, gen_kwargs: dict):
    """A ``stream_generate`` stand-in for a stage call that yields
    ``_PIECE_DONE`` after each piece of the read, then the same chunks
    ``stream_generate`` would. Falls through to plain ``stream_generate``
    when mlx-vlm would not chunk this read. Only for ``_PIECE_READ_MODELS``:
    the photo path splits Qwen3.5's vision tower by layer."""
    import mlx.core as mx
    from mlx_vlm import PromptCacheState, stream_generate
    from mlx_vlm.generate.ar import _chunked_prefill_enabled
    from mlx_vlm.generate.common import generation_stream
    from mlx_vlm.models import cache as mlx_cache
    from mlx_vlm.speculative.utils import speculative_prefill_kwargs
    from mlx_vlm.utils import prepare_inputs

    images = gen_kwargs.get("image")
    inputs = prepare_inputs(
        processor, images=images, prompts=prompt,
        image_token_index=getattr(model.config, "image_token_index", None),
        add_special_tokens=_add_special_tokens(model, processor),
    )
    input_ids = inputs["input_ids"]
    pixel_values = inputs.get("pixel_values")
    mask = inputs.get("attention_mask")
    extra = {k: v for k, v in inputs.items()
             if k not in ("input_ids", "pixel_values", "attention_mask")}
    piece_tokens = _READ_PIECE_TOKENS
    features = None
    if pixel_values is not None:
        piece_tokens = _PHOTO_READ_PIECE_TOKENS
        dtype = model.vision_tower.patch_embed.proj.weight.dtype
        features = yield from _encode_image_in_layers(
            model, pixel_values.astype(dtype), extra["image_grid_thw"])
    drafter = gen_kwargs.get("draft_model")
    policy_kwargs = dict(extra)
    if drafter is not None:
        policy_kwargs.update(
            speculative_prefill_kwargs(gen_kwargs["draft_kind"], drafter))
    lm = model.language_model
    prompt_cache = mlx_cache.make_prompt_cache(lm)
    with mx.stream(generation_stream):
        emb = model.get_input_embeddings(
            input_ids, pixel_values, mask=mask, cached_image_features=features,
            **extra)
    embeds = emb.inputs_embeds
    if embeds.shape[1] - 1 <= piece_tokens or not _chunked_prefill_enabled(
        model, input_ids=input_ids, inputs_embeds=embeds,
        prompt_cache=prompt_cache, draft_model=drafter,
        draft_kind=gen_kwargs.get("draft_kind"), prefill_kwargs=policy_kwargs,
    ):
        if features is None:
            yield from stream_generate(model, processor, prompt, **gen_kwargs)
            return
        # The encoding is done; hand it over rather than encode again.
        yield from stream_generate(
            model, processor, prompt, input_ids=input_ids,
            pixel_values=pixel_values, mask=mask,
            cached_image_features=features, **extra, **gen_kwargs,
        )
        return
    piece_kwargs = {**extra, **{
        k: v for k, v in emb.to_dict().items()
        if k != "inputs_embeds" and v is not None
    }}
    yield from _read_span(model, input_ids, embeds, prompt_cache, piece_kwargs,
                          piece_tokens, photo=features is not None)
    state = PromptCacheState()
    state.update(input_ids.flatten().tolist()[:-1], prompt_cache)
    yield from _hand_over(
        lm, input_ids.shape[1], drafter,
        lambda **position: stream_generate(
            model, processor, prompt, input_ids=input_ids,
            pixel_values=pixel_values, mask=mask, prompt_cache_state=state,
            **position, **extra, **gen_kwargs,
        ),
    )


def _hand_over(lm, prompt_len: int, drafter, start):
    """Run ``start`` (``stream_generate`` over the read prefix) so the final
    prompt token gets the position mlx-vlm's own read gives it.

    Without a drafter, ``stream_generate`` primes the model's position state
    from the full prompt itself. With one, ``generate_step`` clears that
    state before its first step, and Qwen would then place the final token
    at position 0 instead of after the cached prefix. So: pass that token's
    position explicitly (cache offset plus the read's delta) and, once it is
    read, put back the state the pieces left, which every later step and the
    speculative rounds position from."""
    if drafter is None:
        yield from start()
        return
    settled = (lm._position_ids, lm._rope_deltas)
    first = True
    for chunk in start(position_ids=lm._rope_deltas + (prompt_len - 1)):
        if first:
            lm._position_ids, lm._rope_deltas = settled
            first = False
        yield chunk


def _read_span(model, ids, embeds, prompt_cache, piece_kwargs, piece_tokens,
               stops=(), at_stop=None, start=0, photo=False):
    """Read every token but the last of ``ids``/``embeds`` into
    ``prompt_cache``, one piece per step, yielding ``_PIECE_DONE`` after
    each (mlx-vlm's own chunk loop). ``start`` is how many tokens the cache
    already holds. A piece never runs past a length in ``stops``; on
    reaching one, ``at_stop(length)`` is called. ``photo``: the pieces of a
    photo read, run under the photo cache limit (``_read_step``)."""
    import mlx.core as mx

    lm = model.language_model
    done = start
    stops = sorted(stops)
    while embeds.shape[1] > 1:
        n = min(piece_tokens, embeds.shape[1] - 1)
        n = min([n] + [s - done for s in stops if s > done])
        # Stream and wired-memory limit per piece, as ``stream_generate``
        # sets them for its own read, and never held across a yield: a
        # suspended read must not leave them set while a chat runs.
        with _read_step(model, photo):
            lm(inputs=ids[:, :n], inputs_embeds=embeds[:, :n],
               cache=prompt_cache, n_to_process=n, **piece_kwargs)
            mx.eval([c.state for c in prompt_cache])
        embeds = embeds[:, n:]
        ids = ids[:, n:]
        done += n
        if done in stops and at_stop is not None:
            at_stop(done)
        mx.clear_cache()
        yield _PIECE_DONE


# ── Chat reuse that stays exact on Qwen3.5 ───────────────────────────────────
# mlx-vlm's prefix reuse cuts the cache back to the tokens the new prompt
# shares with the last one, but only its attention layers can be cut back.
# Qwen3.5 also has linear-attention layers, which hold one running state:
# mlx-vlm leaves that as it was after the whole previous call, so the new
# turn was read on top of the old turn's text and answer (measured: a turn-2
# code-word question answered from turn 1's notes). And with the drafter,
# the new tokens were read at position 0 rather than after the reused ones.
#
# So on these models chat restarts only from points it saved: there the
# linear layers' state was copied, and the attention cache is simply cut
# back to the same length. The points are the end of the leading system
# messages (the static preamble, shared by every turn) and the end of the
# conversation before the reply starts (shared by the next call, which
# appends to it). The provider reads the rest itself, in pieces, and hands
# the final token over as for a stage read, which gives it the right
# position with the drafter.


class _ChatReuse:
    """The saved cache and restart points of the last chat call (owner
    thread only; one chat call holds it at a time)."""

    def __init__(self):
        self.token_ids: list[int] | None = None  # tokens the cache holds, in order
        self.cache = None
        self.points: dict[int, list] = {}  # length -> linear-layer states there

    def take(self, ids: list[int]):
        """Hand the saved cache to a call reading ``ids``, rewound to the
        longest saved point the two prompts share: ``(cache, length,
        points still valid)``, or ``(None, 0, {})`` when there is none. The
        saved state is given up either way, so a call stopped mid-read leaves
        the next one cold rather than reading a half-written cache."""
        cache, saved, points = self.cache, self.token_ids, self.points
        self.cache, self.token_ids, self.points = None, None, {}
        if cache is None or saved is None:
            return None, 0, {}
        shared = 0
        for a, b in zip(saved, ids):
            if a != b:
                break
            shared += 1
        usable = {n: s for n, s in points.items() if n <= min(shared, len(ids) - 1)}
        if not usable:
            return None, 0, {}
        length = max(usable)
        for c, state in zip(cache, usable[length]):
            if state is None:
                c.trim(c.offset - length)
            else:
                c.state = list(state)
        return cache, length, usable

    def keep(self, ids: list[int], cache, points: dict, own: list[int]) -> None:
        """Save the cache after a call has read ``ids``, with the states at
        that prompt's own restart points ``own`` only. An older point this
        call restarted from is not kept: each conversation turn would
        otherwise add one, each a copy of every linear layer's state."""
        self.token_ids, self.cache = list(ids), cache
        self.points = {n: points[n] for n in own if n in points}


def _linear_states(prompt_cache) -> list:
    """The state of each layer that cannot be cut back (``None`` for the
    attention layers, which can)."""
    return [None if c.is_trimmable() else list(c.state) for c in prompt_cache]


def _restart_points(model, processor, messages, ids, tokenize) -> list[int]:
    """Token lengths in ``ids`` where a later chat call can restart: where
    the leading system messages end, and where the whole conversation ends
    (before the reply's prompt). Each is kept only if it is a prefix of this
    prompt."""
    from mlx_vlm.prompt_utils import apply_chat_template

    def render(msgs):
        text = apply_chat_template(
            processor, getattr(model, "config", {}), msgs,
            add_generation_prompt=False, num_images=0, enable_thinking=False,
        )
        return tokenize(text)[0].tolist()

    def shared(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    leading = 0
    while leading < len(messages) and messages[leading].get("role") == "system":
        leading += 1
    candidates = []
    try:
        candidates.append(render(messages))
    except Exception:
        pass
    if 0 < leading < len(messages):
        # Templates may refuse system messages alone, so the preamble's end
        # is where two renderings part ways that differ only in the text of
        # the message after it.
        role = messages[leading].get("role")
        try:
            a = render(messages[:leading] + [{"role": role, "content": "a"}])
            b = render(messages[:leading] + [{"role": role, "content": "b"}])
            candidates.append(a[:shared(a, b)])
        except Exception:
            pass
    return sorted({len(p) for p in candidates
                   if 0 < len(p) < len(ids) and ids[:len(p)] == p})


def _read_chat(model, processor, messages, prompt, gen_kwargs, reuse: _ChatReuse):
    """A ``stream_generate`` stand-in for a text chat call on a model with
    ``_ChatReuse``: restart from the longest saved point this prompt shares
    with the last chat call, read the rest in pieces (saving the linear
    layers' state at this prompt's own restart points), then hand the final
    token over to ``stream_generate``."""
    import mlx.core as mx
    from mlx_vlm import PromptCacheState, stream_generate
    from mlx_vlm.generate.common import generation_stream
    from mlx_vlm.models import cache as mlx_cache
    from mlx_vlm.utils import prepare_inputs

    def inputs_of(text):
        return prepare_inputs(
            processor, prompts=text,
            add_special_tokens=_add_special_tokens(model, processor),
        )

    def tokenize(text):
        return inputs_of(text)["input_ids"]

    inputs = inputs_of(prompt)
    input_ids = inputs["input_ids"]
    ids = input_ids[0].tolist()
    lm = model.language_model
    prompt_cache, start, points = reuse.take(ids)
    if prompt_cache is None:
        prompt_cache = mlx_cache.make_prompt_cache(lm)
    own = _restart_points(model, processor, messages, ids, tokenize)
    stops = [n for n in own if n > start]
    with mx.stream(generation_stream):
        embeds = model.get_input_embeddings(input_ids[:, start:], None).inputs_embeds
    # The whole prompt's positions, as mlx-vlm primes them for a reused
    # prefix: the first piece then starts after the reused tokens.
    lm._position_ids, lm._rope_deltas = lm.get_rope_index(input_ids, None, None, None)

    def save(length):
        points[length] = _linear_states(prompt_cache)

    yield from _read_span(model, input_ids[:, start:], embeds, prompt_cache, {},
                          _READ_PIECE_TOKENS, stops, save, start)
    reuse.keep(ids[:-1], prompt_cache, points, own)
    state = PromptCacheState()
    state.update(ids[:-1], prompt_cache)
    yield from _hand_over(
        lm, len(ids), gen_kwargs.get("draft_model"),
        lambda **position: stream_generate(
            model, processor, prompt, input_ids=input_ids,
            mask=inputs.get("attention_mask"), prompt_cache_state=state,
            **position, **gen_kwargs,
        ),
    )


# ── Generation owner ─────────────────────────────────────────────────────────


@dataclass
class _GenRequest:
    call: LlmCall
    model_id: str
    is_chat: bool
    done: threading.Event = field(default_factory=threading.Event)
    # results, written by the owner thread only
    status: LlmStatus | None = None
    exception: Exception | None = None
    payload: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft: float | None = None
    t0: float = field(default_factory=time.monotonic)
    flushed: threading.Event = field(default_factory=threading.Event)
    # owner-internal
    gen: object = None
    pieces: list = field(default_factory=list)
    tmp_images: list = field(default_factory=list)
    owns_chat_prefix: bool = False  # holds the shared chat prefix-cache lease
    # This request's model-level position state, saved after each of its
    # steps and put back before the next (see ``_advance``).
    position_state: tuple | None = None
    # Cooperative cancel (#1043): polled by the owner before each unit of
    # this generation. A dispatched local call is in no scheduler queue and
    # has no HTTP stream, so the kernel CancellationManager.abort() can't
    # reach it — this poll is the only hook. None for calls with no run token.
    should_cancel: object = None  # Callable[[], bool] | None
    # True while the generator is not started or is suspended at one of the
    # piece reader's own boundaries (``_PIECE_DONE``). There it holds no
    # library scope; once mlx-vlm's ``stream_generate`` runs, it holds a
    # process-wide ``wired_limit`` scope across yields, which must not be
    # closed out of order under a chat's nested one.
    between_pieces: bool = True


class _GenerationOwner:
    """The single thread that touches mlx. Requests queue in; the loop
    starts a generator per request and advances live generations one
    chunk at a time. Any live or queued CHAT request freezes non-chat
    generators until chat drains — chat latency is one token-step, not
    one stage-call."""

    def __init__(self):
        self._inbox: "queue.Queue[_GenRequest]" = queue.Queue()
        self._guard = threading.Lock()
        self._thread: threading.Thread | None = None
        self._chat_queued = 0  # chat requests submitted but not yet admitted
        # (model, processor, drafter, draft_kind, draft_block, model_id, chat_prefix)
        self._bundle: tuple | None = None
        # True while one chat generation is using the shared chat prefix-cache;
        # a concurrent chat generation then prefills cold. Owner-thread only.
        self._chat_prefix_busy = False

    def submit(self, req: _GenRequest) -> None:
        with self._guard:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop, name="mlx-generation-owner", daemon=True
                )
                self._thread.start()
            if req.is_chat:
                self._chat_queued += 1
        self._inbox.put(req)

    # ── owner-thread internals ───────────────────────────────────────────

    def _get_bundle(self, model_id: str):
        """Load (or return the cached) model + processor + drafter. Never
        auto-downloads — a missing snapshot raises with the in-app remedy
        so setup diagnostics surface it verbatim."""
        if self._bundle is not None and self._bundle[5] == model_id:
            return self._bundle
        if self._bundle is not None:
            # A DIFFERENT model is requested: unload the old one FIRST.
            # Loading before releasing would briefly co-res two models —
            # the in-process edition of the double-residency that froze
            # 16GB machines. The loop only reaches here with no active
            # generations (switch requests are deferred until drained).
            self._bundle = None
            _release_mlx_memory()
        path = mlx_model_dir(model_id)
        if not path.exists():
            raise FileNotFoundError(
                f"Local model {model_id!r} is not downloaded. Open "
                f"Settings → Local model → Download to fetch it "
                f"(expected at {path})."
            )
        from mlx_vlm import load

        model, processor = load(str(path))
        drafter = None
        draft_kind = None
        draft_block = 0
        pairing = drafter_for_model(model_id)
        if pairing is not None and _mtp_supported_chip():
            drafter_repo, draft_block = pairing
            drafter_path = mlx_model_dir(drafter_repo)
            if drafter_path.exists():
                from mlx_vlm.speculative import load_drafter

                try:
                    drafter, draft_kind = load_drafter(str(drafter_path), kind="mtp")
                except Exception as e:
                    raise RuntimeError(
                        f"Speculative drafter at {drafter_path} exists but "
                        f"failed to load ({e}). Delete the local model in "
                        f"Settings and re-download to repair it."
                    ) from e
        # Fresh prefix cache per model — KV from one model can't warm another.
        # (Reached only when drained, so no chat generation holds the old one.)
        self._chat_prefix_busy = False
        chat_prefix = _build_chat_prefix_cache(model_id, model)
        self._bundle = (
            model, processor, drafter, draft_kind, draft_block, model_id, chat_prefix
        )
        return self._bundle

    def _start(self, req: _GenRequest) -> None:
        """Build the generator for a request (owner thread only)."""
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        model, processor, drafter, draft_kind, draft_block, _, chat_prefix = (
            self._get_bundle(req.model_id)
        )
        messages, image_blobs = _split_multimodal(req.call.messages)
        # mlx-vlm takes images as files/URLs, not inline parts; decoded
        # blobs go through short-lived temp files.
        for blob in image_blobs:
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            f.write(blob)
            f.close()
            req.tmp_images.append(f.name)
        # Model's own chat template, reasoning off — matches the
        # reasoning-off local default. ``enable_thinking`` is a no-op on
        # templates that don't define it.
        prompt = apply_chat_template(
            processor,
            getattr(model, "config", {}),
            messages,
            add_generation_prompt=True,
            num_images=len(req.tmp_images),
            enable_thinking=False,
        )
        max_predict = req.call.max_tokens if req.call.max_tokens > 0 else 4096
        # Drafter on TEXT-ONLY calls: vision + speculative decoding is the
        # fragile combination across the MLX ecosystem (other engines refuse
        # spec modes for multimodal outright); vision outputs are short and
        # speculation buys little there anyway.
        draft_kwargs = (
            {
                "draft_model": drafter,
                "draft_kind": draft_kind,
                "draft_block_size": draft_block,
            }
            if drafter is not None and not req.tmp_images
            else {}
        )
        # Prefix KV reuse: reuse the previous chat call's longest common prefix
        # (the static preamble + any carried history) and prefill only the
        # diverging suffix.
        #
        # CHAT-only, JOBS bypass (human ruling on #1056): reuse is ON for the
        # interactive chat path and OFF for local-mode pipeline jobs. The #1055
        # host routes both through this provider; the phase already says which —
        # CHAT vs every stage phase — so ``req.is_chat`` is the gate. Only one
        # chat generation may hold the shared, in-place-mutated prefix cache at
        # a time (``_chat_prefix_busy``); a concurrent chat generation prefills
        # cold rather than share a mutable cache.
        #
        # Why jobs stay cold: a warm run re-prefills only a short suffix, and on
        # MLX's non-batch-invariant attention kernels that changes the attention
        # reduction order enough to flip a late greedy tie-break into equally
        # valid free text (tool-call structure / query / entry_type preserved;
        # each response is itself deterministic). That is inherent batch non-
        # invariance — see mlx_vlm/apc.py lines 24-38 — NOT a restore bug: the
        # reused KV is numerically exact, and a real bug would show char-0
        # garbage or warm-to-warm non-determinism, neither of which occurs. It
        # is invisible in chat, but pipeline jobs feed the eval fixtures /
        # dataset where byte-deterministic full prefill is required, so they
        # deliberately never touch the cache.
        cache_kwargs = {}
        exact_reuse = isinstance(chat_prefix, _ChatReuse)
        if (req.is_chat and chat_prefix is not None and not self._chat_prefix_busy
                and not (exact_reuse and req.tmp_images)):
            self._chat_prefix_busy = True
            req.owns_chat_prefix = True
            if not exact_reuse:
                cache_kwargs["prompt_cache_state"] = chat_prefix
        gen_kwargs = {
            "image": req.tmp_images or None,
            "max_tokens": max_predict,
            "temperature": 0.0,
            **draft_kwargs,
            **cache_kwargs,
        }
        # A stage call's prompt, text or photo, is read in pieces so a chat
        # can cut in between them (see ``_read_in_pieces``), on the models
        # that was measured on. Chat keeps the one-step read and its prefix
        # cache.
        if (not req.is_chat and req.model_id in _PIECE_READ_MODELS
                and hasattr(model, "language_model")):
            req.gen = _read_in_pieces(model, processor, prompt, gen_kwargs)
        elif req.owns_chat_prefix and exact_reuse:
            req.gen = _read_chat(model, processor, messages, prompt, gen_kwargs,
                                 chat_prefix)
        else:
            req.gen = stream_generate(model, processor, prompt, **gen_kwargs)

    def _finish(self, req: _GenRequest, exc: Exception | None) -> None:
        # Close the generator here, on the owner thread, before anyone is
        # told the call is over: a read stopped mid-way otherwise stays
        # suspended, holding its KV cache and any image tensors, until the
        # owner's next request. Its buffers go back to the system too.
        gen, req.gen = req.gen, None
        if gen is not None:
            unfinished = getattr(gen, "gi_frame", None) is not None
            try:
                gen.close()
            except Exception:
                pass
            del gen
            if unfinished:
                _release_mlx_memory()
        req.exception = exc
        if exc is None:
            req.payload = "".join(req.pieces)
        # Release the chat prefix-cache lease so the next chat turn can warm
        # from this call's cache: stream_generate has stored it back into the
        # shared PromptCacheState on completion, or, with ``_ChatReuse``,
        # ``_read_chat`` saved it once the prompt was read.
        if req.owns_chat_prefix:
            self._chat_prefix_busy = False
            req.owns_chat_prefix = False
        for p in req.tmp_images:
            Path(p).unlink(missing_ok=True)
        # FIFO flush sentinel: run() returning must not race the call's own
        # tail chunks (chat's last tokens must reach the UI before "done").
        if req.call.stream_handler:
            try:
                _dispatch_q.put_nowait((None, req.flushed))
            except queue.Full:
                req.flushed.set()  # chunks are being dropped anyway
        else:
            req.flushed.set()
        req.done.set()

    def _stop_if_cancelled(self, req: _GenRequest) -> bool:
        """Cooperative cancel: a hosted-job pause aborts the run's kernel
        CancellationManager. Stop the generation in place (ABORTED) if so."""
        if req.should_cancel is None:
            return False
        try:
            stop = req.should_cancel()
        except Exception:
            stop = False
        if stop:
            req.status = LlmStatus.ABORTED
            self._finish(req, None)
        return stop

    def _advance(self, req: _GenRequest) -> bool:
        """One chunk of one generation. Returns False when finished."""
        # Polled per unit: per decode token, per read piece, per encoder
        # layer. While a chat runs, the loop also polls stage calls waiting
        # between read pieces; nothing interrupts a step already running,
        # including a chat's own one-step prefill.
        if self._stop_if_cancelled(req):
            return False
        # Qwen-style models keep the current request's position state
        # (``_position_ids`` / ``_rope_deltas``) on the shared model object,
        # and every request overwrites it — mlx-vlm's own code says as much
        # (``_prime_cached_prefix_rope_state``). Interleaved requests each
        # get their own back before their next step.
        lm = getattr(self._bundle[0], "language_model", None) if self._bundle else None
        if lm is not None and req.position_state is not None:
            lm._position_ids, lm._rope_deltas = req.position_state
        try:
            resp = next(req.gen)
            req.between_pieces = resp is _PIECE_DONE
        except StopIteration:
            self._finish(req, None)
            return False
        except Exception as e:
            self._finish(req, e)
            return False
        finally:
            if lm is not None and hasattr(lm, "_rope_deltas"):
                req.position_state = (
                    getattr(lm, "_position_ids", None), lm._rope_deltas
                )
        seg = getattr(resp, "text", "") or ""
        if seg:
            if req.ttft is None:
                req.ttft = time.monotonic() - req.t0
            req.pieces.append(seg)
            if req.call.stream_handler:
                _offer_chunk(req.call.stream_handler, seg)
        req.prompt_tokens = getattr(resp, "prompt_tokens", None) or req.prompt_tokens
        req.completion_tokens = (
            getattr(resp, "generation_tokens", None) or req.completion_tokens
        )
        if getattr(resp, "finish_reason", None) == "length":
            req.status = LlmStatus.CAP_HIT
        return True

    def _admit(self, block: bool) -> _GenRequest | None:
        """Pull one request off the inbox (no _start here: the loop decides
        whether to start it now or defer it for a model switch)."""
        try:
            req = self._inbox.get(block=block)
        except queue.Empty:
            return None
        with self._guard:
            if req.is_chat:
                self._chat_queued -= 1
        return req

    def _loop(self) -> None:
        active: list[_GenRequest] = []
        deferred: list[_GenRequest] = []  # model-switch requests, held until drain
        rr = 0
        while True:
            # drained: start any deferred switch requests (unload happens in
            # _get_bundle now that nothing references the old model)
            if not active and deferred:
                for req in deferred:
                    try:
                        self._start(req)
                        active.append(req)
                    except Exception as e:
                        self._finish(req, e)
                deferred = []
            # admit new arrivals; block only when nothing is generating
            while True:
                req = self._admit(block=not (active or deferred))
                if req is not None:
                    if (
                        self._bundle is not None
                        and req.model_id != self._bundle[5]
                        and active
                    ):
                        # different model while generations are live: hold it
                        # — never unload under an in-flight generation, never
                        # co-res two models
                        deferred.append(req)
                    else:
                        try:
                            self._start(req)
                            active.append(req)
                        except Exception as e:
                            self._finish(req, e)
                if active and self._inbox.empty():
                    break
                if not active and deferred and self._inbox.empty():
                    break
            # chat strict priority: while a chat generation is live or one
            # is queued, non-chat generators stay suspended mid-token
            with self._guard:
                chat_queued = self._chat_queued > 0
            chat_live = [r for r in active if r.is_chat]
            if chat_live:
                # Stage calls wait while a chat runs. A pause still reaches
                # one waiting between read pieces, so a stopped read lets go
                # of its memory now. One already decoding waits for its own
                # turn: closing it would exit its wired-limit scope while
                # the chat's nested one is still open.
                for r in [r for r in active if not r.is_chat and r.between_pieces]:
                    if self._stop_if_cancelled(r):
                        active.remove(r)
                        rr = 0
            if chat_queued and not chat_live:
                continue  # loop back to admit the incoming chat first
            pool = chat_live or active
            rr = (rr + 1) % len(pool)
            req = pool[rr]
            if not self._advance(req):
                active.remove(req)
                rr = 0


_owner = _GenerationOwner()


class MlxProvider(InferenceProvider):
    def __init__(self):
        self._injected_errors: dict[PhaseName, list[LlmStatus]] = {
            phase: [] for phase in PhaseName
        }

    @override
    def name(self) -> str:
        return "MLX (local, bundled)"

    @override
    def run(self, call: LlmCall, execution_env: BoundExecutionEnv) -> LlmResponse:
        model = execution_env.model_spec.model()
        phase: PhaseName = execution_env.phase.name()
        assert phase.does_llm_call()
        if self._injected_errors[phase]:
            return LlmResponse.from_status(self._injected_errors[phase].pop(0), 0)

        _ensure_dispatcher()
        # Cooperative cancel: give the owner a poll onto this run's kernel
        # CancellationManager so a hosted-job pause stops the generation in
        # place. aborted() = the whole run was cancelled; is_skipped(call) =
        # this specific call was ✕-skipped. No manager (eval/offline) → no poll.
        cm = getattr(execution_env, "cancellation_manager", None)
        should_cancel = (
            (lambda: cm.aborted() or cm.is_skipped(call)) if cm is not None else None
        )
        req = _GenRequest(
            call=call, model_id=model, is_chat=phase == PhaseName.CHAT,
            should_cancel=should_cancel,
        )
        _owner.submit(req)
        req.done.wait()
        # bounded: a wedged handler costs this caller ≤2s, never generation
        req.flushed.wait(timeout=2.0)

        duration = time.monotonic() - req.t0
        # A repeat-guard stop is an over-long answer, not a user's skip.
        if (sizing := stop_status(call)) is not None:
            req.status, req.exception, req.payload = sizing, None, None
        return LlmResponse(
            req.status,
            req.payload,
            req.exception,
            req.prompt_tokens,
            req.completion_tokens,
            0, 0,
            req.ttft,
            duration,
        )

    @override
    def inject_errors(self, phase: PhaseName, errors: list[LlmStatus]) -> None:
        self._injected_errors[phase] += errors

    @override
    def attestations(self, models: set[str]) -> list[Attestation]:
        # Local backend — no enclave, no attestation surface.
        return []


def _stderr(msg: str) -> None:
    """Write one diagnostic line to stderr (the sidecar drains it into
    app.log at warn!). Used for the prewarm post-condition so the model +
    cache landing is observable per-run instead of inferred from timing."""
    import sys

    try:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def prewarm_chat_prefix(model_id: str, messages: list[dict]) -> None:
    """Prewarm the chat prefix KV cache for ``model_id`` (issue #1060).

    Entering local mode is the intent signal that the user is about to chat
    locally; loading the resident model then is going to happen regardless,
    so warming the static preamble right after is nearly free and closes the
    cold-first-message gap left by #1057 (which only warms WITHIN a session,
    after message 1).

    This runs ONE throwaway chat generation over ``messages`` — the static
    system+tools preamble — through the same generation owner every real
    chat turn uses. Two things fall out of that single submission:

      * the model is loaded (residency) inside ``_get_bundle`` if it wasn't
        already — the same load the first real turn would otherwise pay;
      * the shared per-session ``PromptCacheState`` is warmed with the
        preamble's KV, so the first real chat turn's common-prefix trim
        reuses it and prefills only its diverging user/CONTEXT tail.

    ``max_tokens=1``: the expensive work is the preamble PREFILL (a single
    MLX forward), which the owner cannot interrupt mid-kernel anyway; we only
    need one token past it so ``stream_generate`` stores the preamble KV back
    into the ``PromptCacheState``. Generating more would just burn GPU.

    Preempt / never-worse (relies on #1055): the request is ``is_chat=True``,
    so it carries the same chat priority a real turn does and never wedges
    behind a multi-minute stage call. A real chat turn arriving mid-prewarm
    waits at most one preamble prefill (== today's cold latency) before the
    owner drains this 1-token request, then reuses the just-warmed cache — or,
    if it races the single-holder ``_chat_prefix_busy`` lease, prefills cold
    exactly as it does today. Either way it is never slower than the current
    cold path.

    Best-effort and synchronous on the CALLER's thread (the sidecar invokes
    it from a daemon thread so the request loop never blocks): any failure —
    a missing model snapshot, an import error — is LOUD-logged to stderr (the
    sidecar drains it into app.log at warn!) and never raised, so the first
    real turn simply pays the cold cost as it would have anyway. Loud, not
    silent: a warm that quietly stops working would look identical to a cold
    baseline while under-delivering the whole feature.

    Post-condition (issue #1060, human ask): both halves must actually have
    landed — the model resident AND the KV cache warmed. Both are verified and
    logged (``[prewarm]`` on stderr → app.log): the bundle holds ``model_id``,
    and the shared ``PromptCacheState`` now carries the preamble's token_ids.
    A missing half is logged as a WARN, not swallowed — that is precisely the
    state that leaves the first message cold.
    """
    t0 = time.monotonic()
    try:
        _ensure_dispatcher()
        already_resident = _owner._bundle is not None and _owner._bundle[5] == model_id
        call = LlmCall(
            id="prewarm",
            messages=messages,
            max_tokens=1,
            previous_call_id="",
            context=None,
            stream_handler=None,
        )
        req = _GenRequest(call=call, model_id=model_id, is_chat=True)
        _owner.submit(req)
        req.done.wait()
        if req.exception is not None:
            raise req.exception
        # Verify BOTH halves landed: model resident + KV cache warmed.
        bundle = _owner._bundle
        model_loaded = bundle is not None and bundle[5] == model_id
        chat_prefix = bundle[6] if bundle is not None else None
        cache_tokens = len(getattr(chat_prefix, "token_ids", None) or [])
        cache_warmed = cache_tokens > 0
        status = "ok" if (model_loaded and cache_warmed) else "INCOMPLETE"
        _stderr(
            f"[prewarm] gen {status}: model_loaded={model_loaded} "
            f"cache_warmed={cache_warmed} cache_tokens={cache_tokens} "
            f"was_resident={already_resident} prompt_tokens={req.prompt_tokens} "
            f"ttft={req.ttft and round(req.ttft, 2)}s "
            f"total={round(time.monotonic() - t0, 1)}s"
        )
    except Exception:
        import traceback

        _stderr(
            f"[prewarm] gen FAILED after {round(time.monotonic() - t0, 1)}s "
            f"(model={model_id}) — first message stays cold; traceback follows"
        )
        traceback.print_exc()
