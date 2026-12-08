import type { FrameRecord } from "$lib/types";

/** Frames-grid order.
 *  - "added": the order frames were written (the server's order).
 *  - "least_similar": furthest from the character's references first, so
 *    strays (wrong characters, background figures) collect at the top.
 *  - "most_similar": closest match first. */
export type FrameSort = "added" | "least_similar" | "most_similar";

/** A frame with no match distance: one dropped into the grid, captured from
 *  a video, or copied into kept/ by hand. Those are stored with distance 0,
 *  which a real match never reaches, so 0 here means "never scored". */
export function isUnscored(f: Pick<FrameRecord, "ccip_distance">): boolean {
  const d = f.ccip_distance;
  return d === 0 || d === null || d === undefined || !Number.isFinite(d);
}

/** Return a new array in the requested order. Unscored frames go last in
 *  both distance orders; ties keep their original order. */
export function sortFrames<T extends Pick<FrameRecord, "ccip_distance">>(
  items: readonly T[],
  mode: FrameSort,
): T[] {
  if (mode === "added") return items.slice();
  const dir = mode === "least_similar" ? -1 : 1;
  return items
    .map((item, i) => ({ item, i, unscored: isUnscored(item) }))
    .sort((a, b) => {
      if (a.unscored !== b.unscored) return a.unscored ? 1 : -1;
      if (!a.unscored) {
        const d = (a.item.ccip_distance - b.item.ccip_distance) * dir;
        if (d !== 0) return d;
      }
      return a.i - b.i;
    })
    .map((x) => x.item);
}
