import type { TriggerCheck, TriggerDecision } from "$lib/types";

/** The user's answer for one frame. Neither set = leave the frame alone. */
export type TriggerChoice = { remove: boolean; add: boolean };
export type TriggerHit = TriggerCheck["others"][number];
export type TriggerGroup = { key: string; owner: string; character: string; hits: TriggerHit[] };

export const hitKey = (h: TriggerHit) => `${h.filename}\u0000${h.character_slug}`;

/** One group per (frame's character, character whose trigger was found). */
export function groupHits(hits: TriggerHit[]): TriggerGroup[] {
  const groups = new Map<string, TriggerGroup>();
  for (const h of hits) {
    const key = `${h.owner_slug}\u0000${h.character_slug}`;
    let g = groups.get(key);
    if (!g) groups.set(key, (g = { key, owner: h.owner_slug, character: h.character_slug, hits: [] }));
    g.hits.push(h);
  }
  return [...groups.values()];
}

/** Only the frames the user picked something for. */
export function decisions(
  hits: TriggerHit[], choices: Record<string, TriggerChoice>,
): TriggerDecision[] {
  return hits.flatMap((h) => {
    const c = choices[hitKey(h)];
    if (!c || (!c.remove && !c.add)) return [];
    return [{
      filename: h.filename,
      character_slug: h.character_slug,
      remove_tag: c.remove,
      add_to_character: c.add,
    }];
  });
}
