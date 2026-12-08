import { isUnscored } from "$lib/frameSort";
import type { FrameRecord } from "$lib/types";

type SpreadItem = Pick<
  FrameRecord,
  "filename" | "video_stem" | "frame_idx" | "tracklet_id" | "ccip_distance"
>;

const sourceOrder = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

/** Scored frames in story order: source (numeric-aware, so "ch2" comes
 *  before "ch10"), then page or frame, then figure, then filename. */
function storyOrder<T extends SpreadItem>(items: readonly T[]): T[] {
  return items
    .filter((f) => !isUnscored(f))
    .sort((a, b) =>
      sourceOrder.compare(a.video_stem, b.video_stem)
      || a.frame_idx - b.frame_idx
      || a.tracklet_id - b.tracklet_id
      || (a.filename < b.filename ? -1 : a.filename > b.filename ? 1 : 0));
}

/** How many picks each source gets. When `n` allows, every source gets at
 *  least one; the rest is split in proportion to each source's size
 *  (largest remainder), so a short chapter isn't skipped. */
function quotas(sizes: number[], n: number): number[] {
  const largestRemainder = (weights: number[], amount: number): number[] => {
    const total = weights.reduce((a, b) => a + b, 0);
    if (total === 0 || amount === 0) return weights.map(() => 0);
    const exact = weights.map((w) => (amount * w) / total);
    const out = exact.map(Math.floor);
    let left = amount - out.reduce((a, b) => a + b, 0);
    const byFraction = exact
      .map((e, i) => ({ i, frac: e - Math.floor(e) }))
      .sort((a, b) => b.frac - a.frac || a.i - b.i);
    for (const { i } of byFraction) {
      if (left === 0) break;
      out[i]++;
      left--;
    }
    return out;
  };
  if (n >= sizes.length) {
    const extra = largestRemainder(sizes.map((s) => s - 1), n - sizes.length);
    return extra.map((e) => e + 1);
  }
  return largestRemainder(sizes, n);
}

/** Pick `n` frames spread evenly through the story. Each source (chapter,
 *  episode) gets its share of `n` (at least one each when `n` allows),
 *  its scored frames in page/frame order are cut into that many equal
 *  stretches, and the closest match (lowest distance; earliest on a tie)
 *  is taken from each stretch. Deterministic. Unscored frames are never
 *  picked. Returns every scored frame when `n` covers them all, and
 *  nothing for a missing, non-integer or non-positive `n`. */
export function evenSpread(items: readonly SpreadItem[], n: number | null | undefined): string[] {
  if (n === null || n === undefined || !Number.isInteger(n) || n <= 0) return [];
  const ordered = storyOrder(items);
  if (n >= ordered.length) return ordered.map((f) => f.filename);
  const groups: SpreadItem[][] = [];
  for (const f of ordered) {
    const last = groups[groups.length - 1];
    if (last && last[0].video_stem === f.video_stem) last.push(f);
    else groups.push([f]);
  }
  const counts = quotas(groups.map((g) => g.length), n);
  const picks: string[] = [];
  groups.forEach((group, gi) => {
    const q = counts[gi];
    for (let k = 0; k < q; k++) {
      const start = Math.floor((k * group.length) / q);
      const end = Math.floor(((k + 1) * group.length) / q);
      let best = group[start];
      for (let i = start + 1; i < end; i++) {
        if (group[i].ccip_distance < best.ccip_distance) best = group[i];
      }
      picks.push(best.filename);
    }
  });
  return picks;
}

/** The scored frames that `evenSpread(items, n)` leaves out: deleting these
 *  trims the view's scored frames to that spread. Unscored frames are never
 *  included. */
export function outsideSpread(items: readonly SpreadItem[], n: number | null | undefined): string[] {
  const keep = new Set(evenSpread(items, n));
  if (keep.size === 0) return [];
  return storyOrder(items).map((f) => f.filename).filter((fn) => !keep.has(fn));
}
