import { describe, expect, it } from "vitest";
import { filenamesAtOrAbove, isUnscored, sortFrames } from "./frameSort";

const f = (name: string, d: number) => ({ name, ccip_distance: d });
const items = [f("a", 0.1), f("u1", 0), f("b", 0.18), f("c", 0.05), f("d", 0.1), f("u2", 0)];
const names = (xs: { name: string }[]) => xs.map((x) => x.name);

describe("sortFrames", () => {
  it("keeps the original order for 'added'", () => {
    expect(names(sortFrames(items, "added"))).toEqual(["a", "u1", "b", "c", "d", "u2"]);
  });
  it("puts the least similar first and unscored last", () => {
    expect(names(sortFrames(items, "least_similar"))).toEqual(["b", "a", "d", "c", "u1", "u2"]);
  });
  it("puts the most similar first and unscored last", () => {
    expect(names(sortFrames(items, "most_similar"))).toEqual(["c", "a", "d", "b", "u1", "u2"]);
  });
  it("does not change the input", () => {
    const before = names(items);
    sortFrames(items, "least_similar");
    expect(names(items)).toEqual(before);
  });
});

describe("isUnscored", () => {
  it("treats 0 and non-finite distances as unscored", () => {
    expect(isUnscored({ ccip_distance: 0 })).toBe(true);
    expect(isUnscored({ ccip_distance: Infinity })).toBe(true);
    expect(isUnscored({ ccip_distance: 0.12 })).toBe(false);
  });
});

describe("filenamesAtOrAbove", () => {
  const rows = [
    { filename: "a", ccip_distance: 0.15 },
    { filename: "b", ccip_distance: 0.149 },
    { filename: "u", ccip_distance: 0 },
    { filename: "c", ccip_distance: 0.19 },
  ];
  it("includes the boundary and skips unscored frames", () => {
    expect(filenamesAtOrAbove(rows, 0.15)).toEqual(["a", "c"]);
  });
  it("selects nothing for a missing or invalid cut-off", () => {
    for (const bad of [null, undefined, NaN, 0, -1]) {
      expect(filenamesAtOrAbove(rows, bad)).toEqual([]);
    }
  });
});
