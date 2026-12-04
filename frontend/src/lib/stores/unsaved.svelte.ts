/** One place that knows whether any settings screen has unapplied edits,
 *  so every way of leaving it (tab, project, sub-tab, reload) can ask
 *  Save / Discard / Cancel first. Screens register while mounted. */

export type UnsavedGuard = {
  /** Shown in the dialog, e.g. "training settings". */
  label: string;
  dirty: () => boolean;
  /** Returns false when saving failed (the dialog then stays open). */
  save: () => Promise<boolean>;
  discard: () => void;
};

class UnsavedStore {
  private guards = $state<Map<symbol, UnsavedGuard>>(new Map());
  /** The navigation waiting on the dialog, if it is open. */
  pending = $state<(() => void) | null>(null);
  saving = $state(false);

  register(guard: UnsavedGuard): () => void {
    const id = Symbol(guard.label);
    this.guards = new Map(this.guards).set(id, guard);
    return () => {
      const next = new Map(this.guards);
      next.delete(id);
      this.guards = next;
    };
  }

  dirtyGuards(): UnsavedGuard[] {
    return [...this.guards.values()].filter((g) => g.dirty());
  }

  get dirty(): boolean {
    return this.dirtyGuards().length > 0;
  }

  /** Run `go` now if nothing is unsaved, else after the user decides. */
  leave(go: () => void | Promise<void>) {
    if (!this.dirty) {
      void go();
      return;
    }
    this.pending = () => void go();
  }

  async save() {
    const go = this.pending;
    this.saving = true;
    try {
      for (const g of this.dirtyGuards()) {
        if (!(await g.save())) return; // keep the dialog open
      }
    } finally {
      this.saving = false;
    }
    this.pending = null;
    go?.();
  }

  discard() {
    const go = this.pending;
    for (const g of this.dirtyGuards()) g.discard();
    this.pending = null;
    go?.();
  }

  cancel() {
    this.pending = null;
  }
}

export const unsaved = new UnsavedStore();
