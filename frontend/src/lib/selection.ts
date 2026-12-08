/** Pure selection model. Stateless w.r.t the items array — caller passes
 * the current ordered list on every click so shift-click ranges are computed
 * against what the user actually sees. */
export class SelectionModel {
  private _selected = new Set<string>();
  // The anchor is the item last clicked without shift, kept by name rather
  // than position: a re-sort, move or delete between clicks shifts
  // positions, and a stored index would then extend from the wrong item.
  private _anchor: string | null = null;

  selected(): Set<string> {
    return new Set(this._selected);
  }

  anchor(): string | null {
    return this._anchor;
  }

  count(): number {
    return this._selected.size;
  }

  has(item: string): boolean {
    return this._selected.has(item);
  }

  click(
    items: readonly string[],
    index: number,
    mods: { shift: boolean; ctrl: boolean },
  ): void {
    const target = items[index];
    if (target === undefined) return;

    const anchorIndex = this._anchor === null ? -1 : items.indexOf(this._anchor);
    if (mods.shift && anchorIndex >= 0) {
      const from = Math.min(anchorIndex, index);
      const to = Math.max(anchorIndex, index);
      const next = new Set<string>();
      for (let i = from; i <= to; i++) next.add(items[i]);
      this._selected = next;
      // Anchor unchanged on shift-click.
      return;
    }

    if (mods.ctrl) {
      if (this._selected.has(target)) this._selected.delete(target);
      else this._selected.add(target);
      this._anchor = target;
      return;
    }

    this._selected = new Set([target]);
    this._anchor = target;
  }

  selectAll(items: readonly string[]): void {
    this._selected = new Set(items);
  }

  clear(): void {
    this._selected.clear();
  }

  remove(items: Iterable<string>): void {
    for (const i of items) this._selected.delete(i);
  }
}
