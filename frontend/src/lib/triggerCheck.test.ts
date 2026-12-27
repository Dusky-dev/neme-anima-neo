import { describe, expect, it } from "vitest";
import { decisions, groupHits, hitKey } from "./triggerCheck";

const hit = (filename: string, owner_slug: string, character_slug: string) =>
  ({ filename, owner_slug, character_slug });
const hits = [hit("a", "yui", "mio"), hit("a", "yui", "ritsu"), hit("b", "yui", "mio")];

describe("trigger check", () => {
  it("groups by the frame's character and the trigger's character", () => {
    expect(groupHits(hits).map((g) => [g.owner, g.character, g.hits.length])).toEqual([
      ["yui", "mio", 2],
      ["yui", "ritsu", 1],
    ]);
  });

  it("sends only frames with a choice, kept apart per character", () => {
    expect(decisions(hits, {
      [hitKey(hits[1])]: { remove: true, add: true },
      [hitKey(hits[2])]: { remove: false, add: false },
    })).toEqual([
      { filename: "a", character_slug: "ritsu", remove_tag: true, add_to_character: true },
    ]);
  });
});
