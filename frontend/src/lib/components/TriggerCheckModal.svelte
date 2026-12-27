<script lang="ts">
  import { onMount } from "svelte";
  import * as api from "$lib/api";
  import { UNSORTED_FILTER_SENTINEL } from "$lib/api";
  import { focusTrap } from "$lib/actions/focusTrap";
  import { framesStore } from "$lib/stores/frames.svelte";
  import { projectsStore } from "$lib/stores/projects.svelte";
  import { toasts } from "$lib/stores/toasts.svelte";
  import { viewStore } from "$lib/stores/view.svelte";
  import { decisions, groupHits, hitKey, type TriggerChoice, type TriggerGroup } from "$lib/triggerCheck";
  import type { TriggerCheck } from "$lib/types";

  // Trigger words left among the tags. The frame's own trigger is simply
  // removed (training puts it in front of every caption). For another
  // character's trigger the user picks, per frame or for a whole group:
  // remove the tag, add the frame to that character, both, or neither.

  type Props = { onclose: () => void };
  const { onclose }: Props = $props();

  const PAGE = 48;

  // Fixed for the life of the dialog, so an answer can't land in another project.
  const slug = projectsStore.active?.slug ?? "";
  let characters = $derived(projectsStore.active?.characters ?? []);
  let anyTrigger = $derived(characters.some((c) => c.trigger_token.trim()));

  let result = $state<TriggerCheck | null>(null);
  let error = $state<string | null>(null);
  let applying = $state(false);
  let choices = $state<Record<string, TriggerChoice>>({});
  let shown = $state<Record<string, number>>({}); // tiles rendered per group

  let groups = $derived(result ? groupHits(result.others) : []);
  let picked = $derived(result ? decisions(result.others, choices) : []);
  let removals = $derived(picked.filter((d) => d.remove_tag).length);
  let additions = $derived(picked.filter((d) => d.add_to_character).length);
  let nothing = $derived(!!result && result.own.length === 0 && result.others.length === 0);

  onMount(async () => {
    try {
      result = await api.checkTriggers(slug);
    } catch (e) {
      error = String(e);
    }
  });

  const known = (s: string) => characters.some((c) => c.slug === s);
  const nameOf = (s: string) => characters.find((c) => c.slug === s)?.name ?? "Unsorted";
  const triggerOf = (s: string) => characters.find((c) => c.slug === s)?.trigger_token ?? "";
  const frames = (n: number) => `${n.toLocaleString()} frame${n === 1 ? "" : "s"}`;
  const addLabel = (g: TriggerGroup) => `${known(g.owner) ? "Add" : "Move"} to ${nameOf(g.character)}`;
  const allSet = (g: TriggerGroup, what: keyof TriggerChoice) =>
    g.hits.every((h) => choices[hitKey(h)]?.[what]);

  function set(key: string, what: keyof TriggerChoice, on: boolean) {
    choices[key] = { ...(choices[key] ?? { remove: false, add: false }), [what]: on };
  }

  function toggleAll(g: TriggerGroup, what: keyof TriggerChoice) {
    const on = !allSet(g, what);
    for (const h of g.hits) set(hitKey(h), what, on);
  }

  async function apply() {
    if (!result || applying) return;
    applying = true;
    error = null;
    try {
      const r = await api.applyTriggerCheck(slug, {
        own: result.own.map((o) => o.filename),
        others: picked,
      });
      if (projectsStore.active?.slug === slug) {
        // Tiles drop their cached tags; the refresh shows copies and moves.
        for (const fn of r.untagged) framesStore.markRetagged(fn);
        const filter = viewStore.characterFilter;
        await framesStore.refresh(slug, {
          source: viewStore.sourceFilter ?? undefined,
          query: viewStore.tagQuery || undefined,
          characterSlug:
            filter === "all" ? undefined : filter === "unsorted" ? UNSORTED_FILTER_SENTINEL : filter,
        });
      }
      const done = [
        r.untagged.length && `removed trigger words from ${frames(r.untagged.length)}`,
        r.copied.length && `added ${frames(r.copied.length)} to another character`,
        r.moved.length && `moved ${frames(r.moved.length)} out of Unsorted`,
        r.skipped && `skipped ${r.skipped.toLocaleString()} that changed since the check`,
      ].filter(Boolean).join(", ");
      toasts.success(done ? done[0].toUpperCase() + done.slice(1) : "Nothing to change");
      onclose();
    } catch (e) {
      error = String(e);
    } finally {
      applying = false;
    }
  }

  const chip = (on: boolean) =>
    on
      ? "bg-accent-500/25 border-accent-500 text-slate-100"
      : "bg-ink-950 border-ink-700 text-slate-400 hover:text-slate-200 hover:bg-ink-800";
</script>

<div
  class="fixed inset-0 bg-black/60 z-40 flex items-center justify-center"
  role="dialog"
  aria-modal="true"
  aria-labelledby="trigger-check-title"
  tabindex="-1"
  onmousedown={(e) => { if (e.target === e.currentTarget && !applying) onclose(); }}
>
  <div
    class="bg-ink-900 border border-ink-700 rounded-xl p-5 max-w-4xl w-full mx-4 max-h-[90vh] flex flex-col shadow-2xl"
    role="document"
    use:focusTrap={{ onEscape: () => { if (!applying) onclose(); } }}
  >
    <h2 id="trigger-check-title" class="text-lg font-semibold mb-1">Trigger words in tags</h2>
    <p class="text-xs text-slate-500 mb-4">
      Checks the tags of every frame in the project, not just the ones in view.
      Descriptions are not checked or changed.
    </p>

    <div class="overflow-y-auto min-h-0 space-y-5 text-sm text-slate-300">
      {#if !result && !error}
        <p class="text-slate-400">Checking…</p>
      {:else if result && !anyTrigger}
        <p>No character has a trigger word yet. Set one under Training → Identity.</p>
      {:else if nothing}
        <p>No trigger words found in {frames(result?.checked ?? 0)}.</p>
      {:else if result}
        {#if result.own.length > 0}
          <section>
            <h3 class="font-medium text-slate-100">
              {frames(result.own.length)} tagged with {characters.length > 1 ? "their own character's" : "the"} trigger word
            </h3>
            <p class="text-xs text-slate-500 mt-0.5">
              Apply removes it from the tags. Training adds it in front of every caption by itself.
            </p>
          </section>
        {/if}

        {#each groups as g (g.key)}
          <section>
            <div class="flex flex-wrap items-center gap-2 mb-2">
              <div class="flex-1 min-w-[16rem]">
                <h3 class="font-medium text-slate-100">
                  {frames(g.hits.length)} in {nameOf(g.owner)} tagged with {nameOf(g.character)}'s trigger word
                </h3>
                <p class="text-xs text-slate-500 mt-0.5">
                  <span class="font-mono text-slate-400">{triggerOf(g.character)}</span> ·
                  {known(g.owner)
                    ? `Adding makes a copy for ${nameOf(g.character)}; the frame also stays in ${nameOf(g.owner)}.`
                    : `Moving takes the frame out of Unsorted.`}
                </p>
              </div>
              <button
                type="button"
                onclick={() => toggleAll(g, "remove")}
                aria-pressed={allSet(g, "remove")}
                class="px-3 py-1 text-xs rounded border {chip(allSet(g, 'remove'))}"
              >Remove tag from all</button>
              <button
                type="button"
                onclick={() => toggleAll(g, "add")}
                aria-pressed={allSet(g, "add")}
                class="px-3 py-1 text-xs rounded border {chip(allSet(g, 'add'))}"
              >{addLabel(g)}: all</button>
            </div>
            <ul class="grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-3">
              {#each g.hits.slice(0, shown[g.key] ?? PAGE) as h (h.filename)}
                {@const key = hitKey(h)}
                {@const c = choices[key]}
                <li class="space-y-1">
                  <img
                    src={api.frameImageUrl(slug, h.filename)}
                    alt={h.filename}
                    title={h.filename}
                    loading="lazy"
                    class="w-full h-36 object-contain rounded bg-ink-950 border border-ink-700"
                  />
                  <button
                    type="button"
                    onclick={() => set(key, "remove", !c?.remove)}
                    aria-pressed={!!c?.remove}
                    class="w-full px-2 py-1 text-xs rounded border truncate {chip(!!c?.remove)}"
                  >Remove tag</button>
                  <button
                    type="button"
                    onclick={() => set(key, "add", !c?.add)}
                    aria-pressed={!!c?.add}
                    title={addLabel(g)}
                    class="w-full px-2 py-1 text-xs rounded border truncate {chip(!!c?.add)}"
                  >{addLabel(g)}</button>
                </li>
              {/each}
            </ul>
            {#if g.hits.length > (shown[g.key] ?? PAGE)}
              <button
                type="button"
                onclick={() => (shown[g.key] = (shown[g.key] ?? PAGE) + PAGE)}
                class="mt-2 text-xs text-slate-500 hover:text-slate-300 underline"
              >Show more ({(g.hits.length - (shown[g.key] ?? PAGE)).toLocaleString()} left)</button>
            {/if}
          </section>
        {/each}
      {/if}
      {#if error}
        <p class="text-red-400">{error}</p>
      {/if}
    </div>

    <div class="flex items-center justify-end gap-2 mt-5">
      {#if groups.length > 0}
        <p class="flex-1 text-xs text-slate-500">
          {#if picked.length === 0}
            Frames with nothing picked are left as they are.
          {:else}
            {removals.toLocaleString()} to untag, {additions.toLocaleString()} to add.
            The rest are left as they are.
          {/if}
        </p>
      {/if}
      {#if nothing || (result && !anyTrigger)}
        <button
          type="button"
          onclick={onclose}
          class="px-4 py-2 text-xs rounded gradient-accent text-white"
        >Close</button>
      {:else}
        <button
          type="button"
          onclick={onclose}
          disabled={applying}
          class="px-4 py-2 text-xs rounded bg-ink-800 hover:bg-ink-700 text-slate-300 btn-disabled"
        >Cancel</button>
        <button
          type="button"
          onclick={apply}
          disabled={!result || applying || (result.own.length === 0 && picked.length === 0)}
          class="px-4 py-2 text-xs rounded gradient-accent text-white btn-disabled"
        >{applying ? "Applying…" : "Apply"}</button>
      {/if}
    </div>
  </div>
</div>
