import type { RefImage } from "$lib/types";

/** Refs Extract will actually use for a source: not opted out, and the
 *  file still on disk (a ref deleted outside the app is skipped). */
export function usableRefCount(refs: readonly RefImage[], excluded: readonly string[]): number {
  return refs.filter((r) => !r.missing && !excluded.includes(r.path)).length;
}
