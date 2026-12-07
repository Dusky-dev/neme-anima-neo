import { describe, expect, it } from "vitest";
import { TRAINING_FIELD_GROUPS, groupTrainingKeys } from "./trainingFieldGroups";

describe("groupTrainingKeys", () => {
  it("keeps group order and drops keys the server doesn't offer", () => {
    const groups = groupTrainingKeys(["caption_mode", "rank", "alpha"]);
    expect(groups).toEqual([
      { title: "Adapter & optimizer", keys: ["rank", "alpha"] },
      { title: "Captioning", keys: ["caption_mode"] },
    ]);
  });

  it("puts unknown keys under Other", () => {
    const groups = groupTrainingKeys(["rank", "brand_new_knob"]);
    expect(groups.at(-1)).toEqual({ title: "Other", keys: ["brand_new_knob"] });
  });

  it("never lists a preset-owned key or a key twice", () => {
    const all = TRAINING_FIELD_GROUPS.flatMap((g) => g.keys);
    expect(new Set(all).size).toBe(all.length);
    for (const k of ["learning_rate", "gradient_accumulation_steps", "epochs"]) {
      expect(all).not.toContain(k);
    }
  });
});
