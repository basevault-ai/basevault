import { describe, it, expect } from "vitest";
import {
  TEE_PROVIDERS,
  DEFAULT_TEE_PROVIDER,
  defaultModelFor,
  isKnownCombo,
  providerDisplayName,
  modelDisplayName,
  defaultStageModels,
  stageMapFromPreset,
  STAGE_MODEL_OPTIONS,
  REASONING_TOGGLE_MODELS,
  VISIBLE_STAGES,
  optionsForStage,
  TEE_VISION_MODEL,
} from "./teeProviders";

describe("TEE_PROVIDERS shape", () => {
  it("exposes tinfoil as the only attested provider", () => {
    // Production user-data routing is TEE-only or LOCAL — Tinfoil is
    // the only attested TEE backend in the binary.
    expect(Object.keys(TEE_PROVIDERS).sort()).toEqual(["tinfoil"]);
  });

  it("each provider has a defaultModel that exists in its model list", () => {
    for (const [_id, p] of Object.entries(TEE_PROVIDERS)) {
      const ids = p.models.map((m) => m.id);
      expect(ids).toContain(p.defaultModel);
      expect(p.label).toBeTruthy();
      expect(p.keyEnvVar).toBeTruthy();
      expect(p.verifyCommand).toBeTruthy();
    }
  });

  it("DEFAULT_TEE_PROVIDER is a registered provider", () => {
    expect(TEE_PROVIDERS[DEFAULT_TEE_PROVIDER]).toBeDefined();
  });
});

describe("defaultModelFor", () => {
  it("returns the registered default for known providers", () => {
    // Re-rooted on the extract/budget-anchor model after the mixed-mode
    // preset teardown — actual routing keys on stage_models, this only
    // seeds the legacy tee_model + dropdown muscle-memory.
    expect(defaultModelFor("tinfoil")).toBe("deepseek-v4-1-flash");
  });

  it("returns null for unknown providers", () => {
    expect(defaultModelFor("nope")).toBeNull();
    expect(defaultModelFor(undefined)).toBeNull();
    expect(defaultModelFor("")).toBeNull();
  });
});

describe("isKnownCombo", () => {
  it("accepts registered (provider, model) pairs", () => {
    expect(isKnownCombo("tinfoil", "gpt-oss-120b")).toBe(true);
    expect(isKnownCombo("tinfoil", "glm-5-3")).toBe(true);
    expect(isKnownCombo("tinfoil", "deepseek-v4-1-flash")).toBe(true);
    expect(isKnownCombo("tinfoil", "kimi-k3-1-pro")).toBe(true);
    // Retired by the provider — no longer a selectable combo.
    expect(isKnownCombo("tinfoil", "kimi-k2-6")).toBe(false);
    expect(isKnownCombo("tinfoil", "glm-5-2")).toBe(false);
  });

  it("rejects the retired whole-pipeline preset id", () => {
    // mixed-gpt-oss-kimi-k2-6 was removed from the model list — it's no
    // longer a selectable combo.
    expect(isKnownCombo("tinfoil", "mixed-gpt-oss-kimi-k2-6")).toBe(false);
  });

  it("rejects unregistered model ids on tinfoil", () => {
    // Tinfoil is the only registered provider; an id not in its model
    // list returns false. Unknown providers are covered separately.
    expect(isKnownCombo("tinfoil", "some/unregistered/model")).toBe(false);
  });

  it("rejects unknown providers", () => {
    expect(isKnownCombo("nope", "gpt-oss-120b")).toBe(false);
  });
});

describe("providerDisplayName", () => {
  it("maps known providers to their human label", () => {
    expect(providerDisplayName("tinfoil")).toBe("tinfoil.sh");
    expect(providerDisplayName("ollama")).toBe("ollama");
    expect(providerDisplayName("mlx")).toBe("mlx");
  });

  it("falls back to the raw id for unknown providers", () => {
    expect(providerDisplayName("custom")).toBe("custom");
  });

  it("returns empty string for null/undefined", () => {
    expect(providerDisplayName(null)).toBe("");
    expect(providerDisplayName(undefined)).toBe("");
    expect(providerDisplayName("")).toBe("");
  });
});

describe("modelDisplayName", () => {
  it("formats known TEE model ids with the TEE suffix", () => {
    expect(modelDisplayName("gpt-oss-120b")).toBe("gpt-oss-120b TEE");
    expect(modelDisplayName("glm-5-3")).toBe("glm-5.3 TEE");
    expect(modelDisplayName("deepseek-v4-1-flash")).toBe("deepseek-v4.1-flash TEE");
  });

  it("formats local (ollama) models without a TEE suffix", () => {
    expect(modelDisplayName("qwen3.5:9b")).toBe("qwen3.5:9b");
  });

  it("falls back to the raw id for unregistered models", () => {
    expect(modelDisplayName("some/new/model")).toBe("some/new/model");
  });

  it("returns empty string for null/undefined/empty", () => {
    expect(modelDisplayName(null)).toBe("");
    expect(modelDisplayName(undefined)).toBe("");
    expect(modelDisplayName("")).toBe("");
  });
});

describe("defaultStageModels", () => {
  it("returns one entry per visible stage", () => {
    const map = defaultStageModels();
    const stageIds = VISIBLE_STAGES.map((s) => s.id);
    for (const sid of stageIds) {
      expect(map[sid]).toBeDefined();
      expect(map[sid].model).toBeTruthy();
      expect(typeof map[sid].reasoning).toBe("boolean");
    }
  });

  it("ships extract + entities on deepseek-v4-1-flash reasoning OFF", () => {
    // Mirror of models._DEFAULT_STAGE_MODELS.
    const map = defaultStageModels();
    expect(map.extract).toEqual({ model: "deepseek-v4-1-flash", reasoning: false });
    expect(map.entities).toEqual({ model: "deepseek-v4-1-flash", reasoning: false });
  });

  it("ships entities_dedupe on gemma4-31b reasoning OFF", () => {
    const map = defaultStageModels();
    expect(map.entities_dedupe).toEqual({ model: "gemma4-31b", reasoning: false });
  });

  it("ships patterns + insights + actions on glm-5-3 reasoning OFF", () => {
    const map = defaultStageModels();
    for (const stage of ["patterns", "insights", "actions"]) {
      expect(map[stage]).toEqual({ model: "glm-5-3", reasoning: false });
    }
  });

  it("ships timeprop on deepseek-v4-1-flash reasoning OFF", () => {
    expect(defaultStageModels().timeprop).toEqual({
      model: "deepseek-v4-1-flash", reasoning: false,
    });
  });

  it("ships vision on deepseek-v4-1-flash reasoning OFF", () => {
    expect(TEE_VISION_MODEL).toBe("deepseek-v4-1-flash");
    expect(defaultStageModels().vision).toEqual({
      model: "deepseek-v4-1-flash", reasoning: false,
    });
  });

  it("offers only image-capable models on the vision row", () => {
    // glm-5-3 and gpt-oss-120b reject image input (measured 400s).
    expect(optionsForStage("vision", "tinfoil")).toEqual([
      "deepseek-v4-1-flash", "gemma4-31b",
    ]);
  });
});

describe("kimi-k3-1-pro", () => {
  it("is offered on the text stages with a reasoning toggle", () => {
    for (const stage of ["timeprop", "extract", "patterns"]) {
      expect(optionsForStage(stage, "tinfoil")).toContain("kimi-k3-1-pro");
    }
    expect(REASONING_TOGGLE_MODELS.has("kimi-k3-1-pro")).toBe(true);
    expect(modelDisplayName("kimi-k3-1-pro")).toBe("kimi-k3.1-pro TEE");
  });

  it("leaves the Chat model picker on the chat-checked models", () => {
    expect(optionsForStage("chatbot", "tinfoil")).toEqual([
      "gpt-oss-120b", "glm-5-3", "gemma4-31b", "deepseek-v4-1-flash",
    ]);
  });
});

describe("stageMapFromPreset", () => {
  it("broadcasts a single-model id to every chat stage", () => {
    const map = stageMapFromPreset("glm-5-3");
    // Vision is excluded from chat-stage broadcasting — chat routing
    // only, vision keeps its own ship default.
    for (const [stageId, stage] of Object.entries(map)) {
      // vision + timeprop keep dedicated defaults; the preset only
      // broadcasts to the chat-routed stages.
      if (stageId === "vision" || stageId === "timeprop") continue;
      expect(stage.model).toBe("glm-5-3");
      expect(stage.reasoning).toBe(false);
    }
  });

  it("vision keeps its own ship default when a chat id is broadcast", () => {
    const expected = defaultStageModels().vision;
    const map = stageMapFromPreset("gpt-oss-120b");
    expect(map.vision).toEqual(expected);
  });

  it("single-model broadcast rows always start with reasoning OFF", () => {
    const single = stageMapFromPreset("gpt-oss-120b");
    for (const stage of Object.values(single)) {
      expect(stage.reasoning).toBe(false);
    }
  });

  it("migrates a retired whole-pipeline preset id to the ship default map", () => {
    // A legacy config whose tee_model still holds the removed sentinel
    // must NOT broadcast the (non-existent) id to every stage — it falls
    // back to the ship default per-stage map.
    const map = stageMapFromPreset("mixed-gpt-oss-kimi-k2-6");
    expect(map).toEqual(defaultStageModels());
    for (const stage of Object.values(map)) {
      expect(stage.model).not.toBe("mixed-gpt-oss-kimi-k2-6");
    }
  });

  it("migrates an empty id to the ship default map", () => {
    expect(stageMapFromPreset("")).toEqual(defaultStageModels());
  });
});

describe("STAGE_MODEL_OPTIONS / REASONING_TOGGLE_MODELS contract", () => {
  it("every per-stage option is also in the provider model list", () => {
    for (const [provider, options] of Object.entries(STAGE_MODEL_OPTIONS)) {
      const modelIds = TEE_PROVIDERS[provider].models.map((m) => m.id);
      for (const opt of options) {
        expect(modelIds).toContain(opt);
      }
    }
  });

  it("REASONING_TOGGLE_MODELS only contains tinfoil-side ids (UI guarantee)", () => {
    const tinfoilIds = TEE_PROVIDERS.tinfoil.models.map((m) => m.id);
    for (const id of REASONING_TOGGLE_MODELS) {
      expect(tinfoilIds).toContain(id);
    }
  });
});

describe("retired model ids", () => {
  const RETIRED = ["kimi-k2-6", "glm-5-2", "kimi+glm"];

  it("are not selectable anywhere", () => {
    const ids = TEE_PROVIDERS.tinfoil.models.map((m) => m.id);
    for (const stage of ["vision", "timeprop", "extract", "patterns", "chatbot"]) {
      for (const id of RETIRED) {
        expect(optionsForStage(stage, "tinfoil")).not.toContain(id);
      }
    }
    for (const id of RETIRED) {
      expect(ids).not.toContain(id);
      expect(REASONING_TOGGLE_MODELS.has(id)).toBe(false);
    }
  });

  it("still render a readable label on historical run rows", () => {
    expect(modelDisplayName("kimi-k2-6")).toBe("kimi-k2.6 TEE (retired)");
    expect(modelDisplayName("glm-5-2")).toBe("glm-5.2 TEE (retired)");
  });
});
