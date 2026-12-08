import type { Source } from "./types";

/** A manga source: a folder of page images or a .cbz/.zip archive. It has
 *  pages instead of a timeline, so the row hides the segment editor. */
export function isPageSource(source: Partial<Pick<Source, "kind">>): boolean {
  return source.kind === "pages";
}

export function pagesLabel(count: number | null | undefined): string {
  if (count == null) return "Pages";
  return `${count} page${count === 1 ? "" : "s"}`;
}
