import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("$lib/api", () => ({
  patchTrainingConfig: vi.fn(async (_slug: string, body: Record<string, unknown>) => ({
    config: { rank: 32, epochs: 40, ...body },
  })),
}));

import * as api from "$lib/api";
import { unsaved } from "$lib/stores/unsaved.svelte";
import { trainingStore } from "$lib/stores/training.svelte";
import type { TrainingConfigResponse } from "$lib/types";

describe("unsaved-changes guard", () => {
  it("navigates at once when nothing is dirty", () => {
    const go = vi.fn();
    unsaved.leave(go);
    expect(go).toHaveBeenCalledOnce();
    expect(unsaved.pending).toBeNull();
  });

  it("holds navigation until save, discard or cancel", async () => {
    let dirty = true;
    const save = vi.fn(async () => { dirty = false; return true; });
    const discard = vi.fn(() => { dirty = false; });
    const off = unsaved.register({ label: "x", dirty: () => dirty, save, discard });

    const go = vi.fn();
    unsaved.leave(go);
    expect(go).not.toHaveBeenCalled();
    unsaved.cancel();
    expect(go).not.toHaveBeenCalled();

    unsaved.leave(go);
    await unsaved.save();
    expect(save).toHaveBeenCalledOnce();
    expect(go).toHaveBeenCalledOnce();

    dirty = true;
    unsaved.leave(go);
    unsaved.discard();
    expect(discard).toHaveBeenCalledOnce();
    expect(go).toHaveBeenCalledTimes(2);
    off();
  });

  it("keeps the dialog open when a save fails", async () => {
    const off = unsaved.register({
      label: "x", dirty: () => true, save: async () => false, discard: () => {},
    });
    const go = vi.fn();
    unsaved.leave(go);
    await unsaved.save();
    expect(go).not.toHaveBeenCalled();
    expect(unsaved.pending).not.toBeNull();
    unsaved.cancel();
    off();
    expect(unsaved.dirty).toBe(false);
  });
});

describe("training settings staging", () => {
  beforeEach(() => {
    trainingStore.slug = "p";
    trainingStore.configResp = { config: { rank: 32, epochs: 40 } } as unknown as TrainingConfigResponse;
    trainingStore.discard();
    vi.mocked(api.patchTrainingConfig).mockClear();
  });

  it("stages edits without saving and merges them into config", () => {
    trainingStore.stage({ rank: 16 });
    expect(trainingStore.dirty).toBe(true);
    expect(trainingStore.config?.rank).toBe(16);
    expect(trainingStore.configResp?.config.rank).toBe(32);
    expect(api.patchTrainingConfig).not.toHaveBeenCalled();
  });

  it("drops an edit that is put back to the saved value", () => {
    trainingStore.stage({ rank: 16 });
    trainingStore.stage({ rank: 32 });
    expect(trainingStore.dirty).toBe(false);
  });

  it("applies every staged edit in one PATCH", async () => {
    trainingStore.stage({ rank: 16 });
    trainingStore.stage({ epochs: 60 });
    expect(await trainingStore.apply()).toBe(true);
    expect(api.patchTrainingConfig).toHaveBeenCalledOnce();
    expect(api.patchTrainingConfig).toHaveBeenCalledWith("p", { rank: 16, epochs: 60 });
    expect(trainingStore.dirty).toBe(false);
    expect(trainingStore.configResp?.config.rank).toBe(16);
  });
});
