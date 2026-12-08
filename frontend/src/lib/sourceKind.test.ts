import { describe, expect, it } from "vitest";
import { isPageSource, pagesLabel } from "./sourceKind";

describe("sourceKind", () => {
  it("tells manga sources from videos", () => {
    expect(isPageSource({ kind: "pages" })).toBe(true);
    expect(isPageSource({ kind: "video" })).toBe(false);
    // A server from before this field existed only had videos.
    expect(isPageSource({})).toBe(false);
  });

  it("labels the page count", () => {
    expect(pagesLabel(1)).toBe("1 page");
    expect(pagesLabel(212)).toBe("212 pages");
    expect(pagesLabel(null)).toBe("Pages");
  });
});
