import { describe, expect, it } from "vitest";
import { SelectionModel } from "../src/lib/selection";

describe("SelectionModel shift-click anchor", () => {
  it("extends from the anchor item after the list is re-ordered", () => {
    const s = new SelectionModel();
    s.click(["a", "b", "c", "d", "e"], 1, { shift: false, ctrl: true }); // anchor b
    const resorted = ["e", "d", "c", "b", "a"];
    s.click(resorted, 1, { shift: true, ctrl: false }); // d
    expect([...s.selected()].sort()).toEqual(["b", "c", "d"]);
  });

  it("ignores shift when the anchor item is no longer listed", () => {
    const s = new SelectionModel();
    s.click(["a", "b", "c"], 0, { shift: false, ctrl: false });
    s.click(["b", "c"], 1, { shift: true, ctrl: false });
    expect([...s.selected()]).toEqual(["c"]);
  });
});
