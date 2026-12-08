"""THE model module: shared vocabulary + the model-spec registry.

Vocabulary first — operational ``Mode``, backend ``Provider``, the
local-model storage convention. Then the registry: kernel
``ModelSpec``s for every model the pipeline can call (context windows,
reasoning wire-shapes, concurrency, pacing), per-stage routing resolved
from config through the ONE reader, the extension hooks the eval tree
registers through (shipped EMPTY in the production binary), and the
stage-map materialization the run snapshot / UI views read.

Dispatch resolves through this module, and so do the budget knobs in
``engine.budgets`` — one source, so call sizing and the wire can't
drift apart.

Provider binding: ``Mode.TEE`` → the kernel's attested
``TinfoilProvider``; ``Mode.LOCAL`` → the app-layer Ollama / MLX
providers. The eval-only non-attested provider stays under
``testing/`` and is never referenced here.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import os
import threading
from typing import TYPE_CHECKING, Any, override

from kernel.abstractions import InferenceProvider, ModelSpec
from kernel.enums import Environment
from kernel.scheduler import ThrottledScheduler

if TYPE_CHECKING:
    from kernel.enums import PhaseName



class Mode(str, Enum):
    """User-facing operational category — 2 values.
    Maps 1-to-1 with the UI's mode picker.

    TEE routes through an attested Tinfoil enclave; LOCAL runs on the
    user's own machine via the bundled MLX backend (default) or Ollama
    (opt-in). No non-attested cloud route exists in the production
    binary."""
    LOCAL  = "local"
    TEE    = "tee"


class Provider(str, Enum):
    """The backend service an individual call goes to. Orthogonal to
    Mode but pinned 1-to-1 in production: Mode.TEE → TINFOIL
    (attested), Mode.LOCAL → MLX (primary, bundled) or OLLAMA (opt-in).
    Direct connections only — no aggregator gateway, which would add a
    trust party and reintroduce a single point of failure across
    backends.

    Provider-typed fields elsewhere are widened to ``Provider | str``
    so the eval tree can tag specs with bare-string providers defined
    on its own side; the production enum stays minimal and never names
    a non-attested backend."""
    TINFOIL  = "tinfoil"
    OLLAMA   = "ollama"
    MLX      = "mlx"
    LLAMACPP = "llamacpp"


def _provider_str(p: "Provider | str") -> str:
    """Return the string label of a provider regardless of whether
    it's a ``Provider`` enum member or a bare-string extension tag
    registered by the eval tree."""
    return p.value if isinstance(p, Provider) else str(p)


def _mode_str(m: "Mode | str") -> str:
    """Stringify a mode value regardless of whether it's a ``Mode``
    enum member or a bare-string extension mode."""
    return m.value if isinstance(m, Mode) else str(m)


# Bundled MLX local-inference default: a 4-bit Qwen3.5 9B quant served
# by mlx-vlm — ONE resident model for text stages and vision. The Rust
# layer mirrors this id in DEFAULT_MLX_MODEL; keep the two in sync.
DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-9B-4bit"

# The model's own extracted MTP head as a standalone speculative drafter
# (~150MB). Downloaded alongside the model; optional at runtime (missing
# drafter = plain decoding). Lossless at the greedy local default and
# measured +71% decode on the ship model. Mirrored in the Rust layer's
# DEFAULT_MLX_DRAFTER (delete coupling); keep the two in sync.
DEFAULT_MLX_DRAFTER = "mlx-community/Qwen3.5-9B-MTP-4bit"

# The local embedder (#519, settled on #454/#502): nomic-embed-text-v1.5
# as a GGUF served in-process by llama.cpp-Metal. Same model name on the
# wire and the SAME v1.5 embedding space as Tinfoil's hosted
# nomic-embed-text and the previous BYO-Ollama route, so stored vectors stay
# searchable across routes; reuse is keyed on LOCAL_EMBED_MODEL_ID, so a
# change of serving window re-embeds a file's records once, on its next
# ingest. Fetched by the in-app downloader alongside every local model.
EMBED_GGUF_REPO = "nomic-ai/nomic-embed-text-v1.5-GGUF"
EMBED_GGUF_FILE = "nomic-embed-text-v1.5.Q8_0.gguf"

# The LOCAL embedder's token window: nomic v1.5's 8192, the same window
# Tinfoil serves. Measured with llama.cpp on identical text: local@8192
# equals local@2048 (cos 1.0000) up to 2048 tokens, so stored vectors are
# unchanged, and matches TEE past it (cos 0.997 at ~4.7k tokens, where
# local@2048 drifted to 0.65). One number for the runtime context and both
# specs the embeddings stage reads, so a record over it is trimmed and
# logged by the stage, never cut silently by llama.cpp.
EMBED_LOCAL_CONTEXT = 8192

# The LOCAL embed model's honest serving identity: the upstream HF id plus
# the window it is served at, stamped on specs / llm-calls / run-config
# snapshots. The window is part of the identity because it changes the
# vector of a long input (a 2048-window vector embedded only the first
# 2048 tokens): the kernel call cache and the embedding-reuse keys are
# keyed on this id, so changing the window never serves a vector made at
# another one. The bare "nomic-embed-text" alias remains the TEE wire name
# (the Tinfoil router serves the same v1.5 under that route id); the
# router treats both as the embed route.
LOCAL_EMBED_MODEL_ID = f"nomic-ai/nomic-embed-text-v1.5@ctx{EMBED_LOCAL_CONTEXT}"
_EMBED_MODEL_IDS = frozenset({LOCAL_EMBED_MODEL_ID, "nomic-embed-text"})

# RAM-tiered local model catalog: the auto-pick takes the highest tier the
# machine's unified memory allows; the Settings selector offers every tier
# but disables the ones the machine can't hold. Every entry is a full VLM
# (vision_config verified on each repo) so one resident model serves text
# AND vision at every tier. Drafters are each model's own extracted MTP
# head / official assistant; draft_block values are the measured optima
# (verify cost scales with model size, so bigger models draft shallower).
# Mirrored in the Rust layer's LOCAL_MODEL_TIERS; keep the two in sync.
LOCAL_MODEL_TIERS: list[dict] = [
    {"id": "mlx-community/gemma-4-e4b-it-4bit", "label": "Gemma 4 E4B — smallest, fastest",
     "min_ram_gb": 0, "drafter": "mlx-community/gemma-4-E4B-it-assistant-bf16", "draft_block": 4},
    {"id": DEFAULT_MLX_MODEL, "label": "Qwen3.5 9B — balanced (default)",
     "min_ram_gb": 16, "drafter": DEFAULT_MLX_DRAFTER, "draft_block": 3},
    {"id": "mlx-community/gemma-4-26b-a4b-it-4bit", "label": "Gemma 4 26B-A4B — high quality",
     "min_ram_gb": 24, "drafter": "mlx-community/gemma-4-26B-A4B-it-assistant-bf16", "draft_block": 3},
    {"id": "mlx-community/Qwen3.6-35B-A3B-4bit", "label": "Qwen3.6 35B-A3B — highest quality, fast decode",
     "min_ram_gb": 32, "drafter": "mlx-community/Qwen3.6-35B-A3B-MTP-4bit", "draft_block": 3},
]

_machine_ram_gb_cache: int | None = None


def machine_ram_gb() -> int:
    """Unified memory in GB (sysctl hw.memsize), cached per process."""
    global _machine_ram_gb_cache
    if _machine_ram_gb_cache is None:
        import subprocess
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            _machine_ram_gb_cache = int(out) // (1024 ** 3)
        except Exception:
            _machine_ram_gb_cache = 16  # conservative middle tier on read failure
    return _machine_ram_gb_cache


def default_local_mlx_model() -> str:
    """The highest catalog tier this machine's RAM allows."""
    ram = machine_ram_gb()
    eligible = [t for t in LOCAL_MODEL_TIERS if ram >= t["min_ram_gb"]]
    return eligible[-1]["id"] if eligible else LOCAL_MODEL_TIERS[0]["id"]


def local_model_catalog() -> dict:
    """Catalog for the Settings selector: every tier with an ``enabled``
    flag (RAM-gated) plus the current selection (config override, else the
    RAM-tier auto-pick)."""
    ram = machine_ram_gb()
    selected = local_model_id() if local_backend() == "mlx" else None
    return {
        "ram_gb": ram,
        "models": [
            {**t, "enabled": ram >= t["min_ram_gb"], "selected": t["id"] == selected}
            for t in LOCAL_MODEL_TIERS
        ],
    }


def drafter_for_model(model_id: str) -> tuple[str, int] | None:
    """(drafter_repo, draft_block) for a catalog model, else None."""
    for t in LOCAL_MODEL_TIERS:
        if t["id"] == model_id and t.get("drafter"):
            return t["drafter"], t["draft_block"]
    return None


def mlx_model_dir(model_id: str) -> Path:
    """On-disk location of a downloaded MLX model snapshot. The model
    is fetched here by the in-app downloader (no inference-time auto-
    download). The Hugging Face repo id is kept as a nested path so the
    directory is self-documenting; the Rust delete command mirrors this
    join — keep the two in sync if the convention changes."""
    return Path.home() / ".basevault" / "models" / model_id


# ── Model registry ───────────────────────────────────────────────────────────
# model_id → (sizing_window, output_window, is_small_model). Small models
# get a Tinfoil concurrency carve-out (extra router headroom).
#
# sizing_window: what stages size chunks and batches against — a
# budgeting ceiling at or below what the enclave serves, so a newly-served
# bigger window never silently resizes every chunk. glm-5-3 keeps its
# predecessor glm-5-2's 384K so the stages it inherits keep the budgets
# they were tuned on.
#
# output_window: the ceiling on prompt + max_tokens. Extraction output
# grows with the facts found, not with input size, so extract calls get
# the rest of this window; unused room costs nothing. At or below the
# served window (deploy config --max-model-len: gpt-oss-120b 131072 ·
# gemma4-31b 262144 · glm-5-3 / deepseek-v4-1-flash / kimi-k3-1-pro
# 1048576); 500k on the 1M models bounds a runaway answer.
_TEE_MODELS: dict[str, tuple[int, int, bool]] = {
    "gpt-oss-120b":        (128_000, 131_072, True),
    "gemma4-31b":          (256_000, 262_144, True),
    # Served as Inferact/GLM-5.3-NVFP4 — a 4-bit quantized build. Has no
    # true reasoning-off: its floor is reasoning_effort="low" (see
    # `_reasoning_kwargs`).
    "glm-5-3":             (384_000, 500_000, False),
    "deepseek-v4-1-flash": (256_000, 500_000, False),
    # Kimi K3.1 Pro, post-trained from Kimi K3. Reads images.
    "kimi-k3-1-pro":       (256_000, 500_000, False),
    "nomic-embed-text":    (8_192,   8_192,   True),    # embeddings
}

# The TEE vision model, reasoning OFF. Kept as its own constant so the
# vision choice is a one-line switch: the ship default, the legacy
# `_VISION_MODEL` table and the retired-id rewrite target all read it.
# glm-5-3 (the text successor) rejects images, so vision does not follow
# the text-stage map; deepseek-v4-1-flash reads images (measured exact
# transcript) and turns reasoning off cleanly.
TEE_VISION_MODEL = "deepseek-v4-1-flash"

# Ids the provider removed from its catalog, and the id each stage moves to
# in the one-time config rewrite (Rust `migrate_retired_models`, which
# mirrors this table). "*" = every stage not named; "chat" = the chatbot
# model. The retired ids stay OUT of the registry: an explicit lookup of
# one (`spec_for_model`) raises `RetiredModelError`, and a stage dispatched
# on one fails at its own calls with the provider's model_not_found.
# Nothing is rerouted at call time — ids outside this table and the
# registry still raise.
#
# Every entry names a "vision" target explicitly: the text successor
# glm-5-3 rejects images, so a retired id pinned on the vision stage must
# never fall through to "*".
_RETIRED_TEE_MODELS: dict[str, dict[str, str]] = {
    # Removed from the Tinfoil catalog July 2026.
    "kimi-k2-6": {"*": "glm-5-3", "timeprop": "deepseek-v4-1-flash",
                  "vision": TEE_VISION_MODEL},
    # Removed Sept 2026; Tinfoil names glm-5-3 as the successor.
    "glm-5-2":   {"*": "glm-5-3", "timeprop": "deepseek-v4-1-flash",
                  "vision": TEE_VISION_MODEL},
    # The retired parallel-dispatch preset; both constituents now map to
    # glm-5-3, so the preset collapses to the single model.
    "kimi+glm":  {"*": "glm-5-3", "timeprop": "deepseek-v4-1-flash",
                  "vision": TEE_VISION_MODEL},
}


def retired_successor(model_id: str, stage: str) -> str | None:
    """The id a retired `model_id` is rewritten to on `stage`, or None when
    the id is not retired."""
    targets = _RETIRED_TEE_MODELS.get(model_id)
    if targets is None:
        return None
    return targets.get(stage, targets["*"])


class RetiredModelError(KeyError):
    """A config names a model id the provider has retired."""


def _raise_if_retired(model_id: str) -> None:
    if model_id in _RETIRED_TEE_MODELS:
        raise RetiredModelError(
            f"model {model_id!r} was retired by Tinfoil and is no longer "
            f"served; pick a current model for this stage in Settings"
        )

# Ship-default per-stage map. Mirrored in src/teeProviders.js's
# defaultStageModels() — fresh installs (Python + UI) must agree on
# what gets written into config.json on first init. Vision is
# included so `_STAGE_MODEL_MAP["vision"]` is always present after
# `resolve_stage_models_from_config`, which lets `describe_image`
# read its model from the same map every other stage uses (single
# source of truth + Settings UI surfaces it).
_DEFAULT_STAGE_MODELS: dict[str, dict] = {
    # Ship-default routing: extract/entities on deepseek reasoning OFF;
    # dedupe on gemma reasoning OFF; timeprop, patterns and actions on
    # glm-5-3 at its reasoning floor; insights on glm-5-3 reasoning ON.
    # Vision routes through vision._VISION_MODEL[mode] today; the entry
    # here exists so a stage_models map without an explicit "vision"
    # key still resolves to a usable default. The model id matches
    # `_VISION_MODEL[Mode.TEE]` so plain TEE runs see the same model
    # whether or not config.json carries stage_models.
    #
    "vision":          {"model": TEE_VISION_MODEL, "reasoning": False},
    # Timeprop: glm-5-3 at its floor dates entries from the text's own date
    # stamp where deepseek-v4-1-flash took a release date or carried a stale
    # date forward.
    "timeprop":        {"model": "glm-5-3",      "reasoning": False},
    # Extract + entities: deepseek-v4-1-flash reasoning OFF. Measured
    # against gpt-oss-120b reasoning ON in a blind A/B (judged facts higher
    # on both inputs in every repeat, ~4x the distinct facts on a dense
    # doc, ~2x faster per extract call). It occasionally loops (one item
    # repeated); the extraction repeat guard stops those answers early.
    "extract":         {"model": "deepseek-v4-1-flash", "reasoning": False},
    "entities":        {"model": "deepseek-v4-1-flash", "reasoning": False},
    "entities_dedupe": {"model": "gemma4-31b",   "reasoning": False},
    # Synthesis tail on glm-5-3. "Reasoning False" here still runs at
    # reasoning_effort="low" on the wire — glm-5-3's floor. Insights is the
    # one stage on by default (effort "high"): at the floor it drops or
    # sidelines a pattern that matters; on, that pattern becomes an insight.
    "patterns":        {"model": "glm-5-3",      "reasoning": False},
    "insights":        {"model": "glm-5-3",      "reasoning": True},
    "actions":         {"model": "glm-5-3",      "reasoning": False},
}

# PhaseName → the stage key used for model / reasoning / pacing resolution.
# (entity_dedupe routes to its own model; grouping/summarize share "entities".)
_PHASE_STAGE_KEY: dict[str, str] = {
    "INGESTION_VISION":        "vision",
    "INGESTION_NORMALIZATION": "vision",
    "INGESTION_SPLITTER":      "extract",
    "TIMEPROP":             "timeprop",
    "EXTRACTION_LLM":       "extract",
    "EXTRACTION_COMPLETION": "extract",
    "ENTITY_GROUPING":      "entities",
    "ENTITY_SUMMARIZE":     "entities",
    "ENTITY_DEDUPE":        "entities_dedupe",
    "PATTERNS":             "patterns",
    "INSIGHTS":             "insights",
    "ACTIONS":              "actions",
    "EMBEDDINGS":           "embeddings",
    "CHAT":                 "chat",
}

# Multi-model sentinels: a stage configured with one of these dispatches its
# calls across the constituent models, load-balanced — resolved to a kernel
# CombinedSpec (one constituent ModelSpec each, round-robined by execution_env).
# Empty since the `kimi+glm` preset retired (both constituents now map to
# glm-5-3 — see `_RETIRED_TEE_MODELS`); the dispatch path stays for the
# next pairing.
_MULTI_MODEL_SENTINELS: dict[str, tuple[str, ...]] = {}


def expand_multi_model_sentinel(model_id: str) -> list[str]:
    """Expand a multi-model sentinel to its real-backend constituents.
    Non-sentinel ids return ``[model_id]``."""
    return list(_MULTI_MODEL_SENTINELS.get(model_id, (model_id,)))

# Reasoning is eligible only for these (model, stage) pairs; the actual on/off
# still comes from config, else the ship default (OFF for every stage but
# insights: reasoning-on is slow, so a stage stays off unless measured better).
_REASONING_MODELS = {
    "gpt-oss-120b", "gemma4-31b", "glm-5-3", "deepseek-v4-1-flash",
    "kimi-k3-1-pro",
}
_REASONING_STAGES = {
    "vision", "timeprop", "extract", "entities", "entities_dedupe",
    "patterns", "insights", "actions",
}

# ── Request pacing (seconds between dispatches) ──────────────────────────────
# The production interval was 20s, sized for the Tinfoil router's old
# per-minute rate cap on Kimi (4 req/min). The router no longer has any
# per-minute limit (measured: 12 simultaneous requests per model, all 200,
# no Retry-After); overload is now a per-enclave waiting-queue depth.
# Stepped down 20s -> 10s -> 4s -> 1s. Each model has one spec shared by the
# whole app, so this interval paces every job's calls to that model together;
# at 4s it, not the pool, was the limit (a folder of files never filled the
# pool of 16). gpt-oss-120b keeps its own 4s; pools are unchanged.
_PROD_INTERVAL_S = 1.0
_DEV_INTERVAL_S = 1.0
_GPT_OSS_INTERVAL_S = 4.0
_EMBED_INTERVAL_S = 0.1

# ── Concurrency ──────────────────────────────────────────────────────────────
# Cloud in-flight cap per model. The Tinfoil router's MaxRequestsWaiting is
# a PER-ENCLAVE queue depth (a backend is flagged overloaded when its own
# waiting queue fills), so a model's real headroom is enclaves × queue — e.g.
# glm-5-3 and deepseek-v4-1-flash 7 × 12, gpt-oss-120b 3 × 8 (gpt-oss
# measured clean at 48 concurrent). Small models get 2x. LOCAL serializes
# on one GPU.
_TEE_POOL = 16
_TEE_POOL_SMALL = 32
_LOCAL_POOL = 1


def _is_dev() -> bool:
    return os.environ.get("IS_DEV", "").strip().lower() in {"1", "true", "yes", "on"}


def _read_config() -> dict:
    """The app config (stage_models etc.). Delegates to the ONE existing
    config reader rather than re-parsing config.json here — we reimplement the
    model specs, not the app-config plumbing. (It reads the fixed
    ~/.basevault/config.json; my earlier BASEVAULT_VAULT_ROOT-based read was
    the bug that lost stage_models under the app's env.)

    ``BASEVAULT_STAGE_MODELS_OVERRIDE`` (JSON object, same shape as
    config.json ``stage_models``) overrides the user's per-stage map when
    set — the eval framework's per-suite routing knob. Honored here so
    dispatch AND budget sizing both see the override from the one reader."""
    try:
        from engine.config import _read_app_config
        cfg = _read_app_config()
    except Exception:
        return {}
    smo = os.environ.get("BASEVAULT_STAGE_MODELS_OVERRIDE")
    if smo:
        try:
            import json
            cfg = {**cfg, "stage_models": json.loads(smo)}
        except (ValueError, TypeError):
            pass
    return cfg


def _stage_model_raw(stage: str) -> str:
    """The raw TEE model string for a stage: config.json stage_models override
    (which may be a multi-model SENTINEL like ``kimi+glm``, or a
    registered extension model), else the ship default. Stages outside the
    map fall back to gpt-oss-120b.

    A configured model id is returned VERBATIM, not validated against the
    registry — an id the registry doesn't know must fail loud at the
    per-call spec lookup (the decided policy: a config naming a model the
    build lacks fails visibly instead of silently running another model
    the user didn't choose). Dispatch tolerates unregistered ids with a
    synthesized default-window spec so a real-but-unregistered backend
    model still errors at the provider, not before."""
    configured = _configured_stage_entry(stage)
    if configured is not None:
        return configured["model"]
    entry = _DEFAULT_STAGE_MODELS.get(stage)
    return entry["model"] if entry else "gpt-oss-120b"


def _configured_stage_entry(stage: str) -> dict | None:
    """The stage's config entry as ``{"model", "reasoning"}`` when it names a
    usable model (a non-blank string, bare or under ``model``), else None.
    The one decision both the model and the reasoning lookup read, so a
    stage never takes one from its entry and the other from the ship
    default."""
    sm = _read_config().get("stage_models")
    if not isinstance(sm, dict):
        return None
    raw = sm.get(stage)
    if isinstance(raw, dict) and not isinstance(raw.get("model"), str):
        return None
    return _coerce_stage_models_entry(raw)


def stage_configured_model_id(stage: str) -> str | None:
    """PRIMARY concrete model id for a stage (first constituent of a
    sentinel), or ``None`` for stages outside the per-stage routing map
    (interactive stages like ``rerank`` / ``chatbot`` resolve to the mode
    anchor instead). This is the budget/observability-side lookup —
    dispatch resolves through ``spec_for_stage``."""
    cfg = _read_config()
    sm = cfg.get("stage_models")
    configured = isinstance(sm, dict) and stage in sm
    if not configured and stage not in _DEFAULT_STAGE_MODELS:
        return None
    return _stage_models(stage)[0]


def _stage_models(stage: str) -> list[str]:
    """The concrete model id(s) a stage dispatches across — one for a single
    model, the constituent list for a multi-model sentinel."""
    raw = _stage_model_raw(stage)
    return list(_MULTI_MODEL_SENTINELS.get(raw, (raw,)))


def _stage_model_id(stage: str) -> str:
    """The PRIMARY single model id for a stage (first constituent of a
    sentinel). Used for the mode anchor + reasoning-whitelist resolution."""
    return _stage_models(stage)[0]


def stage_reasoning_toggle(stage: str) -> bool:
    """The per-stage `reasoning` config toggle, un-gated by the whitelist.

    An entry that names a model decides its own reasoning: an explicit
    flag wins, and a missing flag means OFF — for the bare model-id
    shorthand exactly as for a dict without the key (one rule, the one
    `_coerce_stage_models_entry` states). The ship default's flag was
    chosen for the ship default's model, so it never applies to a model
    the config named.

    Only a stage with no usable entry falls back to the ship default,
    model and reasoning together, so an unconfigured install runs the
    same routing Settings would write on first save."""
    configured = _configured_stage_entry(stage)
    if configured is not None:
        return configured["reasoning"]
    entry = _DEFAULT_STAGE_MODELS.get(stage)
    return bool(entry.get("reasoning", False)) if entry else False


def _stage_reasoning(stage: str, mode: Mode) -> bool:
    """Resolved reasoning flag: whitelisted (model, stage) AND the stage's
    toggle. The ship default's flag was measured on Private Cloud, so in any
    other mode only a saved entry turns reasoning on."""
    if _stage_model_id(stage) not in _REASONING_MODELS or stage not in _REASONING_STAGES:
        return False
    if mode != Mode.TEE and _configured_stage_entry(stage) is None:
        return False
    return stage_reasoning_toggle(stage)


def _interval_for(model_id: str) -> float:
    if model_id == "nomic-embed-text":
        return _EMBED_INTERVAL_S
    if _is_dev():
        return _DEV_INTERVAL_S
    if model_id == "gpt-oss-120b":
        return _GPT_OSS_INTERVAL_S
    return _PROD_INTERVAL_S


def _reasoning_kwargs(model_id: str, enabled: bool) -> dict[str, Any]:
    """Per-model-family reasoning wire shape (native; mirrors llm._reasoning_kwargs)."""
    m = model_id.lower()
    if "gpt-oss" in m:
        effort = os.environ.get("EVAL_PERF_GPT_OSS_EFFORT", "medium") if enabled else "low"
        return {"reasoning_effort": effort}
    if "glm" in m:
        # glm-5-3 has NO reasoning-off: its template only knows
        # reasoning_effort low/high/max (default max). Do NOT send
        # chat_template_kwargs.enable_thinking=false — measured on glm-5-3 it
        # zeroes reasoning_tokens but dumps the reasoning INTO `content`
        # ("17 * 23 = 17 * 20 + … = 391391"). "low" is the floor for an
        # off stage (~200 reasoning tokens on an 11k-token prompt).
        return {"reasoning_effort": "high" if enabled else "low"}
    if "deepseek" in m:
        # DeepSeek V4.1's template defaults thinking ON; `thinking` (alias of
        # thinking_mode chat/thinking) turns it off cleanly — measured 0
        # reasoning tokens, answer intact.
        return {"extra_body": {"chat_template_kwargs": {"thinking": bool(enabled)}}}
    if "kimi" in m:
        # Tinfoil documents Kimi K3.1 Pro as always reasoning, but
        # `thinking=false` turns it off cleanly: measured 0 reasoning
        # tokens, answer intact, nothing spilled into `content`. On is
        # effort "high", like glm-5-3; the template's own default is "max".
        if enabled:
            return {"reasoning_effort": "high"}
        return {"extra_body": {"chat_template_kwargs": {"thinking": False}}}
    if "gemma" in m:
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": bool(enabled)}}}
    if "qwen" in m:
        # Qwen3.5 is the local Ollama default. Ollama controls thinking via a
        # top-level ``think`` bool (NOT the OpenAI ``extra_body`` shape the
        # Tinfoil-served families use); OllamaProvider.run forwards it. Qwen's
        # own Ollama default is thinking-ON, so this is what makes a
        # reasoning-off stage actually run reasoning-off.
        return {"think": bool(enabled)}
    return {}


class PipelineModelSpec(ModelSpec):
    """Native kernel ``ModelSpec`` — one per (provider, model). Carries its own
    context window, reasoning translation, concurrency cap, and request pacing,
    with no dependency on ``llm.ModelSpec``."""

    def __init__(
        self,
        provider: InferenceProvider,
        model_id: str,
        context_window: int = 131_000,
        max_parallelism: int = 16,
        seconds_between_requests: float = 0.0,
        scheduler: "ThrottledScheduler | None" = None,
        output_window: int | None = None,
    ):
        # Set the fields the scheduler reads BEFORE constructing it
        # (ThrottledScheduler.__init__ calls them). A caller may pass a
        # SHARED scheduler instead (the LOCAL single-lane invariant);
        # pacing/pool config then comes from that scheduler's anchor spec.
        self._model_id = model_id
        self._context_window = context_window
        self._output_window = output_window or context_window
        self._max_parallelism = max_parallelism
        self._seconds_between_requests = seconds_between_requests
        super().__init__(provider, scheduler or ThrottledScheduler(self))

    @override
    def model(self) -> str:
        return self._model_id

    @override
    def context_window(self) -> int:
        return self._context_window

    def output_window(self) -> int:
        """Ceiling on prompt + max_tokens (see `_TEE_MODELS`)."""
        return self._output_window

    @override
    def thinking_kwarg(self, enabled: bool) -> dict[str, Any]:
        return _reasoning_kwargs(self._model_id, enabled)

    @override
    def max_parallelism(self, environment: Environment) -> int:
        return self._max_parallelism

    @override
    def seconds_between_requests(self, environment: Environment) -> float:
        return self._seconds_between_requests


# One spec per (mode, model) so phases sharing a model share its scheduler
# (one pool, one pacing) — patterns / insights / actions all run on the one
# kimi spec; extract on its own gpt-oss spec; dedupe on its own gemma spec.
_SPEC_CACHE: dict[str, PipelineModelSpec] = {}


def _tee_provider() -> InferenceProvider:
    return _guarded_tinfoil_class()()


_GUARDED_TINFOIL: type | None = None


def _guarded_tinfoil_class() -> type:
    """The kernel's Tinfoil provider, with an extraction repeat-guard stop
    reported as a cap hit with no payload: the kernel halves the call, as it
    would an answer cut off by max_tokens, and the looping text can never
    become facts or a cache entry. A subclass, so provider identity checks
    and attestation are unchanged. Built lazily: the Tinfoil SDK import is
    heavy."""
    global _GUARDED_TINFOIL
    if _GUARDED_TINFOIL is None:
        from kernel.tinfoil_provider import TinfoilProvider

        from engine.common.repeat_guard import stop_status

        class GuardedTinfoilProvider(TinfoilProvider):
            def run(self, call, execution_env):
                response = super().run(call, execution_env)
                status = stop_status(call)
                if status is not None:
                    response.status, response.exception = status, None
                    response.payload = None
                return response

        _GUARDED_TINFOIL = GuardedTinfoilProvider
    return _GUARDED_TINFOIL


def _local_provider() -> InferenceProvider:
    cfg = _read_config()
    if str(cfg.get("local_backend", "mlx")).lower() == "ollama":
        from engine.ollama_provider import OllamaProvider
        return OllamaProvider()
    from engine.mlx_provider import MlxProvider
    return MlxProvider()


def _tee_spec_for_model(model_id: str) -> PipelineModelSpec:
    # No retired-id check here: spec BUILD happens eagerly for every phase
    # when the execution env is assembled, so raising here would take down
    # chat and every stage over one retired per-stage id. A retired id on
    # the dispatch path fails at its own calls (provider model_not_found);
    # explicit lookups (`spec_for_model`) raise RetiredModelError.
    key = f"tee::{model_id}"
    if key not in _SPEC_CACHE:
        ctx, out, small = _TEE_MODELS.get(model_id, (128_000, 128_000, False))
        pool = _TEE_POOL_SMALL if small else _TEE_POOL
        _SPEC_CACHE[key] = PipelineModelSpec(
            _tee_provider(), model_id, ctx, pool, _interval_for(model_id),
            output_window=out,
        )
    return _SPEC_CACHE[key]


# CombinedSpec instances for multi-model stages, memoized by sentinel name.
_COMBINED_CACHE: dict[str, ModelSpec] = {}


def _tee_spec_for_stage(stage: str) -> ModelSpec:
    """The TEE spec for a stage. A single model → its ``PipelineModelSpec``; a
    multi-model sentinel (e.g. ``kimi+glm``) → a kernel ``CombinedSpec`` that
    round-robins its calls across both constituents (each with its own
    scheduler + pacing), giving the dual-enclave throughput the config asks
    for."""
    models = _stage_models(stage)
    if len(models) == 1:
        return _tee_spec_for_model(models[0])
    raw = _stage_model_raw(stage)
    if raw not in _COMBINED_CACHE:
        from kernel.abstractions import CombinedSpec
        _COMBINED_CACHE[raw] = CombinedSpec(
            raw, [_tee_spec_for_model(m) for m in models]
        )
    return _COMBINED_CACHE[raw]


def local_backend() -> str:
    """The configured local backend: ``"mlx"`` (primary, bundled —
    default) or ``"ollama"`` (opt-in). Config-only read; instantiates
    nothing, so detect-only callers (setup verification) can branch on
    it without touching provider imports."""
    cfg = _read_config()
    return "ollama" if str(cfg.get("local_backend", "mlx")).lower() == "ollama" else "mlx"


def local_model_id() -> str:
    """The configured local model id for the active local backend."""
    cfg = _read_config()
    if local_backend() == "ollama":
        return str(cfg.get("local_model") or "qwen3.5:9b")
    return str(cfg.get("local_mlx_model") or default_local_mlx_model())


# ── The local schedulers: two lanes ──────────────────────────────────────────
# Local inference dispatches through TWO ThrottledSchedulers, each with a
# thread-pool limit of 1: `_LOCAL_SCHEDULER` carries everything else —
# jobs, vision, embeddings — one dispatch at a time (so a stage call never
# fans out), and `_LOCAL_CHAT_SCHEDULER` carries CHAT on its own lane. The
# second lane exists so a chat call can REACH the generation owner while a
# stage call is mid-flight, instead of queuing behind it at the scheduler
# (the ~17s chat freeze).
#
# This is NOT two concurrent GPU generations. The mlx generation owner
# (mlx_provider._GenerationOwner) is the single GPU-serialization point: it
# advances one request per step and gives any live-or-queued chat STRICT
# priority, so at most one stage + one chat ever reach it and only one
# touches the GPU at a time. That "owner is the serializer" property is
# exactly why a second DISPATCH lane is safe where a single pool>1 scheduler
# is not — pool>1 would let two STAGE calls co-run and double-resident the
# model on a 16GB machine. Chat priority still lives at the owner, never as
# a scheduler-level preemption.
#
# Human decision (#1070): this two-lane design supersedes the prior
# one-scheduler / no-side-lane rule. Both schedulers are anchored to
# whichever spec on their lane is built first; every local spec is built
# with the same (zero) spacing, so anchor choice is immaterial.
#
# No dispatch spacing on local lanes. Spacing exists for the remote
# provider's rate limit; a local lane runs one call at a time and the owner
# serializes the GPU, so a wait between dispatches can only leave the model
# idle. It also let a chat turn share its lane with its own lookups: on a
# spaced lane a 13 ms embed would hold the turn's next chat call.
#
# A chat turn's embeddings (its lookups' query vectors, and the answered
# turn's own ingest) ride the CHAT lane. On the shared lane they queued
# behind whatever stage call was in flight — a whole read or a whole image
# call — at every lookup hop. A turn's calls are sequential, so sharing its
# lane costs nothing. Embeddings run in llama.cpp, not through the
# generation owner. Pipeline and ingestion embeddings stay on the shared
# lane.
_LOCAL_SCHEDULER = None
_LOCAL_CHAT_SCHEDULER = None
_LOCAL_ROUTER = None
# Choosing a local lane, building its first spec and publishing that lane
# happen under one lock: the first builds of a lane can come from different
# threads (a chat turn's env and a pipeline env), and each would otherwise
# start, and keep, a scheduler of its own. Reentrant: the router singleton
# is created under it too, from inside ``_make_local_spec``.
_LOCAL_LANES_LOCK = threading.RLock()


class LocalRouterProvider(InferenceProvider):
    """The single provider behind the single local scheduler.

    The kernel scheduler dispatches every queued call through ITS spec's
    provider — so with one shared scheduler, one provider must serve all
    local specs and route per call. (Skipping this router sent embedding
    calls into MlxProvider, which failed them 9× per run looking for a
    'nomic-embed-text' MLX snapshot that will never exist.) Routing key:
    the bound spec's model — embeddings go to Ollama's nomic until the
    in-process embeddings migration; everything else goes to the
    configured local backend."""

    def __init__(self):
        self._mlx = None
        self._ollama = None
        self._embed = None
        # Both local lanes dispatch through this one router, so a backend's
        # first use can come from two threads at once. Each backend is built
        # once, under this lock: two embed providers would load two native
        # contexts, each with its own lock, and run them side by side.
        self._backends_lock = threading.Lock()

    def _mlx_backend(self):
        with self._backends_lock:
            if self._mlx is None:
                from engine.mlx_provider import MlxProvider
                self._mlx = MlxProvider()
            return self._mlx

    def _ollama_backend(self):
        with self._backends_lock:
            if self._ollama is None:
                from engine.ollama_provider import OllamaProvider
                self._ollama = OllamaProvider()
            return self._ollama

    def _embed_backend(self):
        with self._backends_lock:
            if self._embed is None:
                from engine.llamacpp_embed_provider import LlamaCppEmbedProvider
                self._embed = LlamaCppEmbedProvider()
            return self._embed

    def backend_for_model(self, model_id: str):
        if model_id in _EMBED_MODEL_IDS:
            # In-process llama.cpp-Metal (#519) — embeddings no longer
            # need the BYO-Ollama daemon, on EITHER local backend.
            return self._embed_backend()
        if local_backend() == "ollama":
            return self._ollama_backend()
        return self._mlx_backend()

    @override
    def name(self) -> str:
        return "Local (routed)"

    def provider_token(self) -> str:
        return "ollama" if local_backend() == "ollama" else "mlx"

    @override
    def run(self, call, execution_env):
        model_id = execution_env.model_spec.model()
        return self.backend_for_model(model_id).run(call, execution_env)

    @override
    def inject_errors(self, phase, errors) -> None:
        # failure injection targets the local path as a whole; arm both
        # backends so the injection fires regardless of routing. Materialize
        # once up front — a lazy iterator would be drained by the first
        # backend and silently no-op on the second.
        errors = list(errors)
        self._mlx_backend().inject_errors(phase, errors)
        self._ollama_backend().inject_errors(phase, list(errors))
        self._embed_backend().inject_errors(phase, list(errors))

    @override
    def attestations(self, models) -> list:
        return []


def _local_router() -> LocalRouterProvider:
    global _LOCAL_ROUTER
    with _LOCAL_LANES_LOCK:
        if _LOCAL_ROUTER is None:
            _LOCAL_ROUTER = LocalRouterProvider()
        return _LOCAL_ROUTER


def _make_local_spec(
    provider, model_id: str, ctx: int, *, chat: bool = False
) -> PipelineModelSpec:
    # ``provider`` is accepted for call-site readability but every local
    # spec is served by the ONE router — a scheduler dispatches through its
    # anchor spec's provider, so the anchor must route. Chat rides its own
    # scheduler lane (``_LOCAL_CHAT_SCHEDULER``, see the two-lane note above);
    # everything else shares ``_LOCAL_SCHEDULER``. Spacing is zero on both
    # (see the note above).
    global _LOCAL_SCHEDULER, _LOCAL_CHAT_SCHEDULER
    with _LOCAL_LANES_LOCK:
        sched = _LOCAL_CHAT_SCHEDULER if chat else _LOCAL_SCHEDULER
        spec = PipelineModelSpec(
            _local_router(), model_id, ctx, 1, 0.0, scheduler=sched,
        )
        if chat:
            if _LOCAL_CHAT_SCHEDULER is None:
                _LOCAL_CHAT_SCHEDULER = spec.scheduler()
        elif _LOCAL_SCHEDULER is None:
            _LOCAL_SCHEDULER = spec.scheduler()
        return spec


def _local_spec() -> PipelineModelSpec:
    model_id = local_model_id()
    ctx = 64_000 if local_backend() == "ollama" else 32_768
    key = f"local::{model_id}"
    if key not in _SPEC_CACHE:
        _SPEC_CACHE[key] = _make_local_spec(_local_provider(), model_id, ctx)
    return _SPEC_CACHE[key]


def _local_chat_spec() -> PipelineModelSpec:
    """Chat's OWN spec AND own scheduler lane (``_LOCAL_CHAT_SCHEDULER``).
    Same model and router as every other local spec, but a separate pool=1
    scheduler so a chat call reaches the generation owner without queuing
    behind an in-flight stage call at the shared lane. GPU work stays
    serialized at the owner, which preempts for chat — see the two-lane
    note above (#1070)."""
    model_id = local_model_id()
    ctx = 64_000 if local_backend() == "ollama" else 32_768
    key = f"local-chat::{model_id}"
    if key not in _SPEC_CACHE:
        _SPEC_CACHE[key] = _make_local_spec(
            _local_provider(), model_id, ctx, chat=True
        )
    return _SPEC_CACHE[key]


def _stage_key_for_phase(phase_name: "PhaseName") -> str:
    return _PHASE_STAGE_KEY.get(phase_name.name, phase_name.stage_name().value)


# ── Extension (eval-only) mode registry ──────────────────────────────────────
# The production engine resolves only the core modes (``Mode.TEE`` / attested,
# ``Mode.LOCAL``). Eval-only modes (e.g. the non-attested ``"test"`` mode)
# register a single anchor ``ModelSpec`` here at runtime — used for EVERY LLM
# phase of a pipeline run in that mode, mirroring the legacy
# ``llm.register_mode(MODE_TEST, spec)`` single-anchor behavior on the new
# kernel path. The eval tree (``testing/eval/_eval_specs``) populates this via
# ``BASEVAULT_RUNTIME_EXTENSIONS`` at subprocess startup; the production engine
# ships it EMPTY, so no non-attested provider is referenced from this module
# (the same trust boundary the ``testing/``-only eval-provider code preserves).
_EXTENSION_MODE_SPECS: dict[str, ModelSpec] = {}

# Per-MODEL extension specs, keyed by model_id. Spec resolution must be
# total over the ids config can legitimately carry — extension modes may
# put extension model ids into the per-stage routing (config /
# BASEVAULT_STAGE_MODELS_OVERRIDE), and ``spec_for_model`` must resolve
# them for budget sizing. Same trust boundary as the mode registry
# above: the production binary ships this EMPTY and exposes only the
# registration hook; extension specs live out of tree.
_EXTENSION_MODEL_SPECS: dict[str, ModelSpec] = {}


def register_mode_spec(mode_token: str, spec: ModelSpec) -> None:
    """Register a single anchor kernel ``ModelSpec`` for an eval-only mode
    (e.g. ``"test"``). Used for every LLM phase of a pipeline run in that mode."""
    _EXTENSION_MODE_SPECS[str(mode_token)] = spec


def is_extension_mode(mode_token: str) -> bool:
    """True iff an extension mode anchor is registered under this token."""
    return str(mode_token) in _EXTENSION_MODE_SPECS


def extension_mode_tokens() -> list[str]:
    """Registered extension mode tokens (for mode-validation diagnostics)."""
    return sorted(_EXTENSION_MODE_SPECS)


def register_model_spec(spec: ModelSpec) -> None:
    """Register an extension ``ModelSpec`` keyed by its model id.

    Refuses to shadow a production TEE model id: the registry is
    single-keyed on model_id, so allowing ``glm-5-3`` here would
    silently re-route a production model's spec. Idempotent:
    re-registering the same id replaces the prior entry."""
    model_id = spec.model()
    if model_id in _TEE_MODELS:
        raise ValueError(
            f"register_model_spec: {model_id!r} is a production TEE model "
            f"id; extension specs may not shadow production models."
        )
    _EXTENSION_MODEL_SPECS[model_id] = spec


def spec_for_model(model_id: str) -> ModelSpec:
    """The kernel ``ModelSpec`` for a single concrete model id: a
    registered extension spec, else the TEE spec. Raises ``KeyError``
    for an unknown id — every model used anywhere must be either a
    registered TEE model or a registered extension, so window /
    pacing quirks are respected uniformly."""
    ext = _EXTENSION_MODEL_SPECS.get(model_id)
    if ext is not None:
        return ext
    _raise_if_retired(model_id)
    if model_id in _TEE_MODELS:
        return _tee_spec_for_model(model_id)
    raise KeyError(
        f"no registered ModelSpec for model id {model_id!r} "
        f"(known TEE models: {sorted(_TEE_MODELS)}; extension models: "
        f"{sorted(_EXTENSION_MODEL_SPECS)})"
    )


def provider_token(spec: ModelSpec) -> str:
    """Compact provider tag ("tinfoil" / "mlx" / "ollama" / ...) for a
    kernel spec — the label run-config snapshots and API-key checks key
    on. Extension providers may expose ``provider_token()``;
    otherwise their verbose ``name()`` is used verbatim."""
    p = spec.inference_provider()
    from kernel.tinfoil_provider import TinfoilProvider
    if isinstance(p, TinfoilProvider):
        return "tinfoil"
    if isinstance(p, LocalRouterProvider):
        return p.provider_token()
    from engine.mlx_provider import MlxProvider
    if isinstance(p, MlxProvider):
        return "mlx"
    from engine.ollama_provider import OllamaProvider
    if isinstance(p, OllamaProvider):
        return "ollama"
    token = getattr(p, "provider_token", None)
    return token() if callable(token) else str(p.name())


def _mode_token(mode) -> str:
    """Normalize a mode (``Mode`` str-enum or a bare extension string) to its
    string token for registry lookup."""
    return mode.value if isinstance(mode, Mode) else str(mode)


def _extension_spec(mode):
    """The registered anchor spec for an extension mode, or ``None`` for the
    core modes / an unregistered mode."""
    return _EXTENSION_MODE_SPECS.get(_mode_token(mode))


def spec_for_stage(phase_name: "PhaseName", mode: Mode) -> ModelSpec:
    """The kernel ``ModelSpec`` for a phase: the stage's resolved model(s) (per
    the default map / config.json), bound to the mode's provider + pacing. A
    multi-model sentinel resolves to a ``CombinedSpec``."""
    stage = _stage_key_for_phase(phase_name)
    if mode == Mode.LOCAL:
        return _local_spec()
    if mode == Mode.TEE:
        return _tee_spec_for_stage(stage)
    ext = _extension_spec(mode)
    if ext is not None:
        return ext
    raise ValueError(f"No kernel ModelSpec builder for mode {mode!r}")


def spec_for_mode(mode: Mode) -> PipelineModelSpec:
    """The mode anchor spec (the extract-stage model). Kept for callers that
    want a representative spec without a phase (tests / eval)."""
    if mode == Mode.LOCAL:
        return _local_spec()
    if mode == Mode.TEE:
        return _tee_spec_for_model(_stage_model_id("extract"))
    ext = _extension_spec(mode)
    if ext is not None:
        return ext
    raise ValueError(f"No kernel ModelSpec builder for mode {mode!r}")


def embedding_spec_for_mode(mode: Mode, *, chat: bool = False) -> PipelineModelSpec:
    """Kernel ``ModelSpec`` for the embeddings model (``nomic-embed-text``, the
    provider's embeddings branch). TEE → Tinfoil (0.1s pacing); LOCAL →
    in-process llama.cpp.

    ``chat=True`` is for the embeddings a chat turn makes: on LOCAL they ride
    the chat lane instead of queuing behind stage calls on the shared lane
    (see the lane note above). Other modes have no lanes, so the flag changes
    nothing there."""
    chat_lane = chat and mode == Mode.LOCAL
    key = f"embed{'-chat' if chat_lane else ''}::{_mode_token(mode)}"
    if key not in _SPEC_CACHE:
        # LOCAL embeds in-process (llama.cpp-Metal GGUF, #519); TEE and
        # eval-only modes (e.g. "test")
        # use the attested Tinfoil embeddings branch — commodity cloud LLM
        # providers don't serve nomic-embed-text, so eval-mode embeddings
        # always run on the real embed provider.
        if mode == Mode.LOCAL:
            from engine.llamacpp_embed_provider import LlamaCppEmbedProvider
            _SPEC_CACHE[key] = _make_local_spec(
                LlamaCppEmbedProvider(), LOCAL_EMBED_MODEL_ID, EMBED_LOCAL_CONTEXT,
                chat=chat_lane,
            )
        else:
            _SPEC_CACHE[key] = PipelineModelSpec(
                _tee_provider(), "nomic-embed-text", 8_192, _TEE_POOL_SMALL, _EMBED_INTERVAL_S,
            )
    return _SPEC_CACHE[key]


def vision_spec_for_mode(mode: Mode) -> PipelineModelSpec:
    """Kernel ``ModelSpec`` for the vision (INGESTION) model. TEE → the
    configured vision model. LOCAL → the SAME resident local model as the
    text stages: mlx-vlm keeps the vision tower loaded, so vision shares
    the one in-process model instead of routing to a second backend (the
    two-model co-residency that OOM'd 16GB boxes). The opt-in Ollama
    backend keeps its own vision route."""
    if mode == Mode.TEE:
        return _tee_spec_for_model(_stage_model_id("vision"))
    ext = _extension_spec(mode)
    if ext is not None:
        return ext
    key = "vision::local"
    if key not in _SPEC_CACHE:
        if local_backend() == "ollama":
            from engine.ollama_provider import OllamaProvider
            cfg = _read_config()
            model_id = str(cfg.get("local_model") or "qwen3.5:9b")
            _SPEC_CACHE[key] = _make_local_spec(OllamaProvider(), model_id, 64_000)
        else:
            from engine.mlx_provider import MlxProvider
            model_id = local_model_id()
            _SPEC_CACHE[key] = _make_local_spec(MlxProvider(), model_id, 32_768)
    return _SPEC_CACHE[key]


def chat_spec_for_mode(mode: Mode) -> ModelSpec:
    """Kernel ``ModelSpec`` for the CHAT phase. Chat does NOT route through
    ``stage_models`` — its model is configured under the SEPARATE ``chatbot``
    config key (``resolve_chatbot_from_config``, ship default ``glm-5-2`` =
    ``DEFAULT_CHATBOT_MODEL``). Resolving chat through the stage-model map
    instead silently falls back to the gpt-oss anchor (``chat`` is absent
    from the ship-default stage map) — the bug that once ran chat on
    gpt-oss. LOCAL uses the local chat model."""
    if mode == Mode.LOCAL:
        return _local_chat_spec()
    if mode != Mode.TEE:
        ext = _extension_spec(mode)
        if ext is not None:
            return ext
        raise ValueError(f"No kernel ModelSpec builder for mode {mode!r}")
    from engine.chatbot import DEFAULT_CHATBOT_MODEL, resolve_chatbot_from_config
    model_id = (
        resolve_chatbot_from_config(_read_config()).get("model")
        or DEFAULT_CHATBOT_MODEL
    )
    return _tee_spec_for_model(model_id)


# ── Stage-map materialization (run snapshot / UI / migration views) ─────────
#
#
# Source of truth for "what model runs each stage on Mode.TEE":
# config.json's `stage_models` field — a dict keyed by stage name with
# {"model": "<id>", "reasoning": <bool>} entries. The UI exposes 5 rows
# (extract, entities, patterns, insights, actions).
#
# Migration ladder when `stage_models` is absent in config:
#   - tee_model is a single model id → broadcast to all stages, reasoning OFF.
#   - tee_model is empty / unset / a retired preset id → ship default
#     (`_DEFAULT_STAGE_MODELS`): extract + entities → deepseek-v4-1-flash
#     reasoning OFF (the bulk of call volume); entities_dedupe → gemma4-31b reasoning OFF (a large-prompt
#     bench showed reasoning-ON grinds on the big cross-entity merge;
#     OFF gemma had the best merge correctness); timeprop / patterns /
#     actions → glm-5-3 at its reasoning floor; insights → glm-5-3
#     reasoning ON. Bench refs: the pipeline eval's
#     blind arms comparison (extract + entities), testing/eval/query/results-synthesis-tail-cut.md
#     (synthesis-tail bench, run on the since-retired kimi-k2-6).
#
# Resolution reads live config at each call. Settings → save writes the
# resolved map back into config.json so users see the structured field
# instead of the legacy tee_model after first save.


# Stage ids to include in stage_models config flow. Kept as a single
# tuple constant so resolve_stage_models_from_config + _broadcast_or_default
# don't drift apart when a new stage is added.
_STAGE_MODEL_KEYS: tuple[str, ...] = (
    "vision", "extract", "entities", "entities_dedupe",
    "patterns", "insights", "actions",
)

# Stages that participate in CHAT preset routing. Vision is excluded —
# chat presets describe text routing only, and broadcasting a chat
# model id to vision (e.g. mapping vision → "kimi-k2-6") would route
# describe_image to a chat model that can't process images.
_CHAT_STAGE_KEYS: tuple[str, ...] = (
    "extract", "entities", "entities_dedupe",
    "patterns", "insights", "actions",
)

# ── Retired whole-pipeline model presets ──────────────────────────────────────
#
# Config ids that once selected a whole-pipeline model preset (one
# `tee_model` value expanding to a per-stage map). Per-stage `stage_models`
# (the Settings rows) is the only routing source now, so a config still
# carrying one of these in `tee_model` is treated as unset: the resolvers
# below fall back to the ship per-stage defaults instead of broadcasting the
# id as a backend model. Without this set, such a config would route every
# stage to a model id no registry knows about.
_RETIRED_TEE_MODEL_IDS: frozenset[str] = frozenset({"mixed-gpt-oss-kimi-k2-6"})

def _coerce_stage_models_entry(raw) -> dict | None:
    """Validate one stage_models entry. Returns sanitized
    {"model": str, "reasoning": bool} or None if malformed.
    Accepts a plain model-id string as shorthand for
    {"model": id, "reasoning": false}."""
    if isinstance(raw, str):
        model = raw.strip()
        return {"model": model, "reasoning": False} if model else None
    if not isinstance(raw, dict):
        return None
    model = str(raw.get("model") or "").strip()
    if not model:
        return None
    reasoning = bool(raw.get("reasoning", False))
    return {"model": model, "reasoning": reasoning}

def _broadcast_or_default(cfg: dict) -> dict[str, dict]:
    """Build a stage map by broadcasting legacy `tee_model` to every chat
    stage, or return the ship default when it's unset (or a retired
    preset id — see `_RETIRED_TEE_MODEL_IDS`).

    Vision never picks up the chat anchor — `tee_model` describes chat
    routing, and broadcasting it to vision would point describe_image
    at a model that can't process images. Vision is always filled from
    `_DEFAULT_STAGE_MODELS["vision"]` regardless of the chat anchor;
    the user can override it via Settings (writes to
    `stage_models.vision`)."""
    raw_model = (cfg.get("tee_model") or "").strip() or None
    if raw_model in _RETIRED_TEE_MODEL_IDS:
        raw_model = None
    out: dict[str, dict]
    if raw_model:
        # Broadcast a single model id to chat stages, reasoning OFF.
        # We intentionally do NOT validate it against _MODEL_SPECS here —
        # the per-call resolver does the spec lookup, and an unregistered
        # id surfaces there with the rest of the error context.
        out = {
            stage: {"model": raw_model, "reasoning": False}
            for stage in _CHAT_STAGE_KEYS
        }
    else:
        # Fresh install / unconfigured: ship default.
        out = {stage: dict(entry) for stage, entry in _DEFAULT_STAGE_MODELS.items()}
    # Always backfill vision from the ship default — chat tee_model
    # never owns vision routing.
    out.setdefault("vision", dict(_DEFAULT_STAGE_MODELS["vision"]))
    return out

def resolve_stage_models_from_config(cfg: dict) -> dict[str, dict]:
    """Materialize the full stage routing map from config.

    Returns a dict keyed by every stage in {extract, entities,
    entities_dedupe, patterns, insights, actions}.

    Resolution order:
      1. cfg.stage_models present → use it. Missing stages within that
         field fall back to the next layer (do not silently default;
         partial maps are filled from the broadcast/default below).
      2. cfg.tee_model is a single registered model id → broadcast it
         to every stage with reasoning OFF.
      3. otherwise (unset / a retired preset id) → _DEFAULT_STAGE_MODELS
         (gpt-oss + gemma + kimi).

    Public so the Tauri attestation flow + tests can call it without
    going through module-load global state.
    """
    raw_stage_models = cfg.get("stage_models")
    if isinstance(raw_stage_models, dict):
        sanitized: dict[str, dict] = {}
        for stage in _STAGE_MODEL_KEYS:
            entry = _coerce_stage_models_entry(raw_stage_models.get(stage))
            if entry is not None:
                sanitized[stage] = entry
        if sanitized:
            # Fill any missing visible stage from the broadcast layer
            # below so stage_models can be partial without a half-empty
            # routing table.
            fallback = _broadcast_or_default(cfg)
            for stage in _STAGE_MODEL_KEYS:
                sanitized.setdefault(stage, fallback[stage])
            return sanitized

    # No structured stage_models — derive from legacy tee_model.
    return _broadcast_or_default(cfg)


def unique_models_in_stage_map(stage_map: dict[str, dict] | None = None) -> list[str]:
    """Return the unique model ids in `stage_map` (defaults to the live
    config-resolved map), ordered by first appearance across the
    canonical pipeline stage order so consumers (the UI model rows)
    render in run order.

    Returns an empty list when the map is not populated — callers
    should fall back to the mode-pinned single-model resolution.
    """
    sm = (stage_map if stage_map is not None
          else resolve_stage_models_from_config(_read_config()))
    if not sm:
        return []
    seen: list[str] = []
    # Vision is intentionally excluded from this list — it feeds the
    # UI model rows and routes orthogonally to chat (vision models can't
    # run chat prompts and vice versa), so it doesn't belong in the
    # chat-stage model rollup.
    for stage in ("extract", "entities",
                  "patterns", "insights", "actions"):
        entry = sm.get(stage)
        if not entry:
            continue
        m = entry.get("model")
        if not m:
            continue
        # Multi-model sentinels expand to their real-backend
        # constituents — attestation rows + model-pin diagnostics
        # need every concrete model the run will actually call.
        for real in expand_multi_model_sentinel(m):
            if real not in seen:
                seen.append(real)
    return seen


def stage_model_id(stage: str) -> str | None:
    """Return the raw configured model id for `stage` — may be a
    multi-model sentinel. Stage code reads this before going through
    `_resolve_stage_override` so it can branch on the sentinel without
    a spec lookup. Returns None if the stage is not in the map."""
    entry = resolve_stage_models_from_config(_read_config()).get(stage)
    if not entry:
        return None
    return entry.get("model")
