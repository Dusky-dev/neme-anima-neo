import { describe, expect, it } from "vitest";
import { usableRefCount } from "./refCount";

const ref = (path: string, missing = false) => ({ path, added_at: "", missing });

describe("usableRefCount", () => {
  it("skips opted-out refs and refs whose file is gone", () => {
    const refs = [ref("/r/a.png"), ref("/r/b.png", true), ref("/r/c.png")];
    expect(usableRefCount(refs, ["/r/c.png"])).toBe(1);
  });

  it("is zero when every remaining ref is missing", () => {
    expect(usableRefCount([ref("/r/a.png", true)], [])).toBe(0);
  });

  it("treats an older server's refs (no flag) as present", () => {
    expect(usableRefCount([{ path: "/r/a.png", added_at: "" }], [])).toBe(1);
  });
});
