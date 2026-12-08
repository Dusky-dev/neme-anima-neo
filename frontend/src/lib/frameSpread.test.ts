import { describe, expect, it } from "vitest";
import { evenSpread, outsideSpread } from "./frameSpread";

// 3 sources ("ch2" sorts before "ch10"), several figures per page.
function make() {
  const out = [];
  let i = 0;
  for (const stem of ["ch10", "ch2", "ch1"]) {
    for (let page = 0; page < 10; page++) {
      for (let fig = 0; fig < 2; fig++) {
        out.push({
          filename: `${stem}__p${page}_f${fig}`, video_stem: stem,
          frame_idx: page, tracklet_id: fig,
          ccip_distance: 0.05 + ((i++ * 37) % 100) / 1000,
        });
      }
    }
  }
  out.push({ filename: "upload", video_stem: "custom", frame_idx: 0, tracklet_id: 0, ccip_distance: 0 });
  return out;
}

describe("evenSpread", () => {
  const items = make(); // 60 scored + 1 unscored

  it("picks exactly n, never unscored, split by source size", () => {
    const keep = evenSpread(items, 12);
    expect(keep).toHaveLength(12);
    expect(new Set(keep).size).toBe(12);
    expect(keep).not.toContain("upload");
    // Three equal sources of 20 → 4 picks each, one per 5-frame stretch of
    // that source in page order.
    for (const stem of ["ch1", "ch2", "ch10"]) {
      const src = items.filter((f) => f.video_stem === stem);
      const mine = keep.filter((fn) => fn.startsWith(`${stem}__`));
      expect(mine).toHaveLength(4);
      mine.forEach((fn, k) => {
        const stretch = src.slice(k * 5, (k + 1) * 5);
        const min = Math.min(...stretch.map((f) => f.ccip_distance));
        const picked = stretch.find((f) => f.filename === fn);
        expect(picked).toBeDefined();
        expect(picked!.ccip_distance).toBe(min);
      });
    }
  });

  it("gives a short source at least one pick when n allows", () => {
    const tiny = { filename: "ch5__p0_f0", video_stem: "ch5", frame_idx: 0, tracklet_id: 0, ccip_distance: 0.19 };
    const keep = evenSpread([...items, tiny], 6);
    expect(keep).toHaveLength(6);
    expect(keep).toContain("ch5__p0_f0");
    // Fewer picks than sources: proportional, so the tiny source may lose out.
    expect(evenSpread([...items, tiny], 3)).toHaveLength(3);
  });

  it("does not depend on input order", () => {
    const shuffled = [...items].reverse();
    expect(evenSpread(shuffled, 12)).toEqual(evenSpread(items, 12));
  });

  it("returns every scored frame when n covers them", () => {
    expect(evenSpread(items, 500)).toHaveLength(60);
  });

  it("selects nothing for a bad n", () => {
    for (const bad of [null, undefined, 0, -3, 2.5, NaN]) {
      expect(evenSpread(items, bad)).toEqual([]);
      expect(outsideSpread(items, bad)).toEqual([]);
    }
  });
});

describe("outsideSpread", () => {
  const items = make();
  it("is the exact complement within the scored frames", () => {
    const keep = evenSpread(items, 12);
    const rest = outsideSpread(items, 12);
    expect(rest).toHaveLength(48);
    expect(rest.filter((fn) => keep.includes(fn))).toEqual([]);
    expect(rest).not.toContain("upload");
  });
  it("is empty when n covers every scored frame", () => {
    expect(outsideSpread(items, 60)).toEqual([]);
  });
});
