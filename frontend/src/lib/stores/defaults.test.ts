import { describe, expect, it } from "vitest";
import { defaultsStore } from "./defaults.svelte";
import type { GlobalSettingsResponse } from "$lib/types";

const resp = (presets: GlobalSettingsResponse["settings"]["presets"]): GlobalSettingsResponse => ({
  settings: { paths: {}, training: { rank: 8 }, presets, thresholds: {}, project: {} },
  builtin: {
    training: { rank: 32 },
    presets: {
      style: { learning_rate: 2e-5, gradient_accumulation_steps: 4, epochs: 40 },
      character: { learning_rate: 5e-5, gradient_accumulation_steps: 2, epochs: 60 },
    },
    thresholds: {},
    project: { llm: {} },
  },
  choices: {},
  path: "/x",
  file_problem: null,
});

describe("defaultsStore presets", () => {
  it("resets preset keys to the project's preset, not a shared value", () => {
    defaultsStore.set(resp({ character: { epochs: 80 } }));
    expect(defaultsStore.training("epochs", "character")).toEqual({ value: 80, source: "global" });
    expect(defaultsStore.training("epochs", "style")).toEqual({ value: 40, source: "built-in" });
    expect(defaultsStore.training("learning_rate", "character")).toEqual({ value: 5e-5, source: "built-in" });
    // Unknown / missing preset falls back to style.
    expect(defaultsStore.training("epochs")).toEqual({ value: 40, source: "built-in" });
    // Non-preset keys are unaffected.
    expect(defaultsStore.training("rank", "character")).toEqual({ value: 8, source: "global" });
  });

  it("presetValues merges the preset's global defaults over its built-ins", () => {
    defaultsStore.set(resp({ style: { epochs: 30 } }));
    expect(defaultsStore.presetValues("style")).toEqual({
      learning_rate: 2e-5, gradient_accumulation_steps: 4, epochs: 30,
    });
    expect(defaultsStore.presetValues("character")?.epochs).toBe(60);
    expect(defaultsStore.presetValues("nope")).toBeNull();
  });
});
