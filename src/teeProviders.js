// TEE provider + model registry for the wizard / settings UI.
//
// Keep in sync with `engine/llm.py` — any (provider, model) listed
// here MUST also be a registered combo in `_build_tee_spec`'s registry,
// otherwise picking it from the dropdown will resolve to a best-effort
// spec swap at runtime (and may silently miss provider-specific quirks
// like `extra_body` or `has_reasoning`).
//
// Tinfoil is the only attested TEE backend. The production app routes
// user data only through TEE or LOCAL; no other cloud provider exists
// in the binary.

// Per-provider model order is fastest → slowest. Default is whatever
// `defaultModel` points to.
export const TEE_PROVIDERS = {
  tinfoil: {
    label: "Tinfoil",
    signupUrl: "https://tinfoil.sh",
    keyPlaceholder: "tf_...",
    keyEnvVar: "TINFOIL_API_KEY",
    verifyCommand: "verify_tinfoil_key",
    // Tagline shown under the "Set up Tinfoil" radio in the wizard
    // and Settings. Keep it short — the trust story in one line.
    tagline:
      "End-to-end encrypted to the enclave. Open-source verifier — don't trust, verify.",
    // Registry of known (provider, model) combos — `isKnownCombo` reads
    // this. Every id MUST also be a registered combo in `_build_tee_spec`'s
    // registry (`engine/llm.py::_MODEL_SPECS`).
    models: [
      { id: "gpt-oss-120b",        label: "GPT-OSS 120B — fastest & lightest" },
      { id: "gemma4-31b",          label: "Gemma 4 31B — fast & light" },
      { id: "deepseek-v4-1-flash", label: "DeepSeek V4.1 Flash — fast, reads images" },
      { id: "glm-5-3",             label: "GLM 5.3 — frontier (4-bit build), always reasons a little" },
      { id: "kimi-k3-1-pro",       label: "Kimi K3.1 Pro — frontier" },
    ],
    // Seeds the legacy `tee_model` field + dropdown muscle-memory. Actual
    // per-stage routing keys on `stage_models` (= `defaultStageModels()`),
    // so this only matters as the budget anchor — deepseek-v4-1-flash is the
    // extract-stage model `_build_tee_spec()` returns as the sizing spec.
    defaultModel: "deepseek-v4-1-flash",
  },
};

export const DEFAULT_TEE_PROVIDER = "tinfoil";

export function defaultModelFor(providerId) {
  return TEE_PROVIDERS[providerId]?.defaultModel ?? null;
}

export function isKnownCombo(providerId, modelId) {
  const p = TEE_PROVIDERS[providerId];
  if (!p) return false;
  return p.models.some((m) => m.id === modelId);
}

// ── Display helpers for the run row + anywhere we surface engine info ───────

const PROVIDER_DISPLAY = {
  tinfoil: "tinfoil.sh",
  ollama:  "ollama",
  mlx:     "mlx",
};

export function providerDisplayName(provider) {
  return PROVIDER_DISPLAY[provider] || provider || "";
}

// Display names — explicit dict, ollama-ish lowercase format, "TEE"
// suffix on Tinfoil entries. Ollama / MLX (local) don't get the suffix.
// Add a row when you register a new ModelSpec; unknown ids fall back
// to the raw model_id so the UI never shows blank.
const MODEL_DISPLAY_NAMES = {
  // Tinfoil (TEE)
  "gemma4-31b":          "gemma4-31b TEE",
  "gpt-oss-120b":        "gpt-oss-120b TEE",
  "glm-5-3":             "glm-5.3 TEE",
  "deepseek-v4-1-flash": "deepseek-v4.1-flash TEE",
  "kimi-k3-1-pro":       "kimi-k3.1-pro TEE",
  // Retired by the provider — kept so historical run rows still read
  // naturally. Never offered as an option.
  "kimi-k2-6":           "kimi-k2.6 TEE (retired)",
  "glm-5-2":             "glm-5.2 TEE (retired)",
  // Synthetic sentinel for a run whose stages route to more than one
  // model. Real routing lives in config.json's stage_models field; this
  // is the run-row label when no single model id describes the run.
  "per-stage":    "per-stage models TEE",
  // Ollama (local — NOT TEE)
  "qwen3.5:9b":   "qwen3.5:9b",
};

// Within-stage parallel-dispatch sentinels — mirror of
// `models._MULTI_MODEL_SENTINELS`. A sentinel id routes the stage across
// one `Scheduler` per constituent pulling from a shared producer.
// Display = the parallel pair with a "(parallel)" suffix. Empty since the
// "kimi+glm" preset retired (it now maps to glm-5-3).
const MULTI_MODEL_SENTINELS = {};

export function modelDisplayName(modelId, mode) {
  if (!modelId) return "";
  // Within-stage parallel-dispatch sentinel: "<a> TEE + <b> TEE (parallel)".
  if (modelId in MULTI_MODEL_SENTINELS) {
    const isTee = mode === "tee" || mode === undefined;  // undefined = legacy callers pre-mode
    const parts = MULTI_MODEL_SENTINELS[modelId];
    const body = parts.map((p) => (isTee ? `${p} TEE` : p)).join(" + ");
    return `${body} (parallel)`;
  }
  return MODEL_DISPLAY_NAMES[modelId] || modelId;
}

// ── Per-stage models registry (UI-side mirror of llm._STAGE_MODEL_MAP) ───────
//
// The visible per-stage rows in Settings. metadata is intentionally
// absent — it tracks extract's choice transparently in the pipeline
// (same model + reasoning), which keeps the UI from looking redundant.
// `entities_dedupe` runs ONE LLM call after the per-entity batches to
// merge fuzzy duplicates (e.g. "Mom" + "Jane Doe"); separate row
// because it can afford a stronger model than the bulk per-entity calls.
// `vision` transcribes images during ingest; orthogonal to chat
// routing (vision models can't run chat prompts and vice versa), so it
// carries its own ship default in `stageMapFromPreset`.
export const VISIBLE_STAGES = [
  { id: "vision",          label: "Vision",          hint: "image transcription (during ingest)" },
  { id: "timeprop",        label: "Time propagation", hint: "date context across splits (full ingest)" },
  { id: "extract",         label: "Extract",         hint: "facts from raw text" },
  { id: "entities",        label: "Entities",        hint: "per-entity canonicalization (~sqrt(N) calls)" },
  { id: "entities_dedupe", label: "Entities dedupe", hint: "single cross-entity merge call" },
  { id: "patterns",        label: "Patterns",        hint: "cross-fact themes per topic" },
  { id: "insights",        label: "Insights",        hint: "high-level synthesis" },
  { id: "actions",         label: "Actions",         hint: "concrete recommendations" },
];

// Models eligible for the per-stage dropdown, keyed by stage id.
// Default key is reused by every chat stage that doesn't have its own
// entry — keeps the historical Tinfoil chat list intact while letting
// the vision row surface vision-capable models. Each entry's id MUST
// also appear in MODEL_DISPLAY_NAMES so the dropdown renders a non-
// blank label. Vision-list order is default-first.
export const STAGE_MODEL_OPTIONS_BY_STAGE = {
  tinfoil: {
    timeprop: [
      "deepseek-v4-1-flash",
      "glm-5-3",
      "gemma4-31b",
      "gpt-oss-120b",
      "kimi-k3-1-pro",
    ],
    default: [
      "gpt-oss-120b",
      "glm-5-3",
      "gemma4-31b",
      "deepseek-v4-1-flash",
      "kimi-k3-1-pro",
    ],
    // The Chat model picker (Settings → Chat). Its own list because a model
    // added for pipeline stages is not automatically checked against the
    // interactive chat protocol.
    chatbot: [
      "gpt-oss-120b",
      "glm-5-3",
      "gemma4-31b",
      "deepseek-v4-1-flash",
    ],
    // Image-capable models only (glm-5-3 and gpt-oss-120b reject images).
    // Default first.
    vision: [
      "deepseek-v4-1-flash",
      "gemma4-31b",
    ],
  },
};

// Legacy export kept for back-compat with the pre-vision Settings
// callsite + the contract test in teeProviders.test.js. Equivalent
// to STAGE_MODEL_OPTIONS_BY_STAGE.tinfoil.default — chat-stage list
// only. New callsites should prefer optionsForStage(stageId, providerId).
export const STAGE_MODEL_OPTIONS = {
  tinfoil: STAGE_MODEL_OPTIONS_BY_STAGE.tinfoil.default,
};

export function optionsForStage(stageId, providerId) {
  const byStage = STAGE_MODEL_OPTIONS_BY_STAGE[providerId];
  if (!byStage) return [];
  return byStage[stageId] || byStage.default || [];
}

// Models with a reasoning on/off control. Mirror of llm._REASONING_WHITELIST
// — rows whose selected model isn't in this set grey out the reasoning
// toggle. Keep in sync when adding a model with reasoning support to
// llm._reasoning_kwargs.
export const REASONING_TOGGLE_MODELS = new Set([
  "gpt-oss-120b",
  "gemma4-31b",
  "glm-5-3",
  "deepseek-v4-1-flash",
  "kimi-k3-1-pro",
]);

// The TEE vision model, reasoning OFF — mirror of
// `models.TEE_VISION_MODEL`. Its own constant so the vision choice is a
// one-line switch (glm-5-3, the text successor, rejects images).
export const TEE_VISION_MODEL = "deepseek-v4-1-flash";

// Default per-stage map shipped to fresh installs. Mirror of
// models._DEFAULT_STAGE_MODELS: extract + entities on deepseek-v4-1-flash
// reasoning OFF (the bulk of call volume);
// entities_dedupe on gemma4-31b reasoning OFF (a large-prompt bench showed
// reasoning-ON grinds on the big cross-entity merge); timeprop on
// deepseek-v4-1-flash reasoning OFF; patterns / insights / actions on
// glm-5-3, whose "reasoning off" is its reasoning_effort=low floor.
export function defaultStageModels() {
  return {
    vision:          { model: TEE_VISION_MODEL, reasoning: false },
    timeprop:        { model: "deepseek-v4-1-flash", reasoning: false },
    extract:         { model: "deepseek-v4-1-flash", reasoning: false },
    entities:        { model: "deepseek-v4-1-flash", reasoning: false },
    entities_dedupe: { model: "gemma4-31b",   reasoning: false },
    patterns:        { model: "glm-5-3",      reasoning: false },
    insights:        { model: "glm-5-3",      reasoning: false },
    actions:         { model: "glm-5-3",      reasoning: false },
  };
}

// Config ids that once selected a whole-pipeline model preset (mirror of
// llm._RETIRED_TEE_MODEL_IDS). Per-stage `stage_models` is the only
// routing source now; a legacy config whose `tee_model` still holds one
// of these is migrated to the ship per-stage defaults rather than
// broadcasting the id as a (non-existent) backend model.
const RETIRED_TEE_MODEL_IDS = new Set(["mixed-gpt-oss-kimi-k2-6"]);

// Translate a legacy single-model `tee_model` id into a per-stage map,
// used to hydrate the Settings rows for a config that predates the
// `stage_models` field. Broadcasts the id to every chat stage with
// reasoning OFF; vision is not part of chat routing (vision models can't
// run chat prompts) so it stays at the ship default. A retired preset id
// (or empty id) yields the full ship default map.
export function stageMapFromPreset(presetModelId) {
  const visionDefault = defaultStageModels().vision;
  if (!presetModelId || RETIRED_TEE_MODEL_IDS.has(presetModelId)) {
    return defaultStageModels();
  }
  return {
    vision:          { ...visionDefault },
    // timeprop keeps its dedicated default rather than inheriting a
    // legacy whole-pipeline preset.
    timeprop:        { ...defaultStageModels().timeprop },
    extract:         { model: presetModelId, reasoning: false },
    entities:        { model: presetModelId, reasoning: false },
    entities_dedupe: { model: presetModelId, reasoning: false },
    patterns:        { model: presetModelId, reasoning: false },
    insights:        { model: presetModelId, reasoning: false },
    actions:         { model: presetModelId, reasoning: false },
  };
}
