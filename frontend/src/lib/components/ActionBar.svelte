<script lang="ts">
  import { framesStore } from "$lib/stores/frames.svelte";
  import { viewStore } from "$lib/stores/view.svelte";
  import { filenamesAtOrAbove, type FrameSort } from "$lib/frameSort";
  import { evenSpread, outsideSpread } from "$lib/frameSpread";
  import { projectsStore } from "$lib/stores/projects.svelte";

  type Props = { onopenTriggerCheck: () => void };
  const { onopenTriggerCheck }: Props = $props();

  let count = $derived.by(() => {
    framesStore.selectionVersion; // reactive dependency
    return framesStore.selection.count();
  });

  let onFramesTab = $derived(viewStore.tab === "frames");
  let total = $derived(framesStore.items.length);
  // When a tag query is active, the count badge renders "X / Y" — Y is the
  // unfiltered count for the current source/kept_only view, served by the
  // backend alongside the filtered list.
  let totalInView = $derived(framesStore.totalInView);
  let queryActive = $derived(viewStore.tagQuery.trim().length > 0);
  let allSelected = $derived(count > 0 && count === total);

  // ---- select by distance (shown while a distance sort is active) ----
  // Selects every scored frame in the view at or above the typed distance;
  // the user then deletes or moves them with the selection pill. There is
  // deliberately no one-click prune: Delete is permanent.
  // A number input binds a number, or null when empty.
  let distanceMin = $state<number | null>(null);
  let distanceMatches = $derived(filenamesAtOrAbove(framesStore.items, distanceMin));
  let distanceSort = $derived(viewStore.frameSort !== "added");

  // ---- even spread (trim a character to N varied frames) ----
  // "Select N" picks N frames spread evenly through the story (closest
  // match in each stretch); "Select the other M" picks the rest, so Delete
  // trims the view to that spread. Per character only: in "All" or
  // "Unsorted" of a multi-character project N would mix characters.
  let spreadN = $state<number | null>(null);
  let multiCharacter = $derived((projectsStore.active?.characters.length ?? 0) > 1);
  let spreadEnabled = $derived(
    !multiCharacter
      || (viewStore.characterFilter !== "all" && viewStore.characterFilter !== "unsorted"),
  );
  let spreadKeep = $derived(spreadEnabled ? evenSpread(framesStore.items, spreadN) : []);
  let spreadRest = $derived(spreadEnabled ? outsideSpread(framesStore.items, spreadN) : []);

  function toggleSelectAll() {
    if (allSelected) framesStore.clear();
    else framesStore.selectAll();
  }

  // ---- tag search (right of the frames-count badge) ----
  // The committed value lives in viewStore.tagQuery (FramesTab depends on
  // it to refresh the list). The input maintains its own draft and pushes
  // to the store after a short debounce so each keystroke doesn't trigger
  // a fresh /api/frames call.
  let queryDraft = $state(viewStore.tagQuery);
  let queryTimer: ReturnType<typeof setTimeout> | null = null;
  const QUERY_DEBOUNCE_MS = 250;

  // Sync inbound changes (e.g. project switch resets the query) into the
  // draft. Crucially, we only READ viewStore.tagQuery here so that's the
  // sole dependency — touching queryDraft inside the effect would track
  // it too, and every keystroke from the input handler would re-fire the
  // effect and overwrite what the user just typed before the debounce
  // could push it to the store. Equal writes are no-ops in Svelte 5,
  // so the unconditional assignment is safe.
  $effect(() => {
    queryDraft = viewStore.tagQuery;
  });

  function onQueryInput(ev: Event) {
    queryDraft = (ev.target as HTMLInputElement).value;
    if (queryTimer) clearTimeout(queryTimer);
    queryTimer = setTimeout(() => {
      viewStore.tagQuery = queryDraft;
    }, QUERY_DEBOUNCE_MS);
  }

  function clearQuery() {
    if (queryTimer) clearTimeout(queryTimer);
    queryDraft = "";
    viewStore.tagQuery = "";
  }
</script>

<!-- Order, left → right: Select all, N frames, tag search. The actions for
     a selection live in SelectionPill, outside this row, so selecting never
     changes the width of the bar. -->
{#if onFramesTab}
  <div class="flex flex-wrap items-center gap-2 whitespace-nowrap">
    <button
      type="button"
      onclick={toggleSelectAll}
      disabled={total === 0}
      class="h-7 px-3 rounded-full text-xs bg-ink-900 border border-ink-700 text-slate-300 hover:bg-ink-800 hover:text-slate-100 btn-disabled inline-flex items-center"
    >
      <!-- Both labels share one grid cell, so the button is always as wide
           as "Deselect all" and toggling never shifts the controls after it.
           The hidden one is visibility:hidden, so it isn't read out. -->
      <span class="grid">
        <span class="col-start-1 row-start-1 {allSelected ? 'invisible' : ''}">Select all</span>
        <span class="col-start-1 row-start-1 {allSelected ? '' : 'invisible'}">Deselect all</span>
      </span>
    </button>

    <span
      class="h-7 px-3 rounded-full text-xs bg-ink-900 border border-ink-700 text-slate-400 inline-flex items-center"
      title={queryActive
        ? `${total} of ${totalInView} matching the search`
        : "Total frames in the current view"}
    >{#if queryActive}{total} / {totalInView}{:else}{total}{/if} frame{(queryActive ? totalInView : total) === 1 ? "" : "s"}</span>

    <!-- Tag search: substring match on the danbooru line, case-insensitive.
         Whitespace-separated tokens are AND-ed; a leading `~` negates a
         token. The input commits to viewStore.tagQuery on a debounce. -->
    <div class="h-7 inline-flex items-center bg-ink-900 border border-ink-700 rounded-full pl-3 pr-1 focus-within:border-accent-500 transition-colors">
      <svg
        viewBox="0 0 16 16"
        class="w-3 h-3 text-slate-500 flex-shrink-0"
        fill="currentColor"
        aria-hidden="true"
      >
        <path d="M11.742 10.344a6.5 6.5 0 1 0-1.397 1.398h-.001c.03.04.062.078.098.115l3.85 3.85a1 1 0 0 0 1.415-1.414l-3.85-3.85a1.007 1.007 0 0 0-.115-.1zM12 6.5a5.5 5.5 0 1 1-11 0 5.5 5.5 0 0 1 11 0z"/>
      </svg>
      <input
        type="search"
        value={queryDraft}
        oninput={onQueryInput}
        placeholder="Filter by tag — try `red ~hat`"
        title={"Whitespace-separated substrings, case-insensitive.\n" +
               "Tokens prefixed with ~ are excluded.\n" +
               "Example: red ~hat — has 'red', not 'hat'."}
        class="bg-transparent border-0 outline-none px-2 text-xs text-slate-200 placeholder:text-slate-500 w-44"
        aria-label="Filter frames by tag"
      />
      {#if queryDraft}
        <button
          type="button"
          onclick={clearQuery}
          title="Clear filter"
          aria-label="Clear filter"
          class="opacity-60 hover:opacity-100 h-5 w-5 inline-flex items-center justify-center text-slate-400 hover:text-slate-200"
        >✕</button>
      {/if}
    </div>

    <button
      type="button"
      onclick={onopenTriggerCheck}
      title={"Look for trigger words among the tags of every frame in the project.\n" +
             "Shows what it found before changing anything."}
      class="h-7 px-3 rounded-full text-xs bg-ink-900 border border-ink-700 text-slate-300 hover:bg-ink-800 hover:text-slate-100 inline-flex items-center"
    >Check triggers</button>

    <!-- Grid order. "Least similar first" collects strays (wrong
         characters, background figures) at the top of a character's view. -->
    <select
      value={viewStore.frameSort}
      onchange={(e) => (viewStore.frameSort = (e.currentTarget as HTMLSelectElement).value as FrameSort)}
      aria-label="Sort frames"
      title={"Order of the frames grid.\n" +
             "Similarity is the match distance to the character's references, measured at extraction.\n" +
             "Hand-added frames have no score and go last."}
      class="h-7 pl-3 pr-7 rounded-full text-xs bg-ink-900 border border-ink-700 text-slate-300 hover:bg-ink-800 focus:border-accent-500 outline-none"
    >
      <option value="added">Order added</option>
      <option value="least_similar">Least similar first</option>
      <option value="most_similar">Most similar first</option>
    </select>

    {#if distanceSort}
      <div
        class="h-7 inline-flex items-center gap-1 bg-ink-900 border border-ink-700 rounded-full pl-3 pr-1 text-xs text-slate-400"
        title={"Select every frame in this view whose match distance is at or above this value.\n" +
               "Then use Delete or Characters in the selection bar. Unscored frames are never selected."}
      >
        <span>dist ≥</span>
        <input
          type="number"
          step="0.005"
          min="0"
          placeholder="0.15"
          bind:value={distanceMin}
          aria-label="Minimum match distance to select"
          class="w-16 bg-transparent border-0 outline-none text-slate-200 placeholder:text-slate-600 tabular-nums"
        />
        <button
          type="button"
          disabled={distanceMatches.length === 0}
          onclick={() => framesStore.selectOnly(distanceMatches)}
          class="h-5 px-2 rounded-full bg-ink-800 text-slate-200 hover:bg-ink-700 btn-disabled tabular-nums"
        >Select {distanceMatches.length.toLocaleString()}</button>
      </div>
    {/if}

    <div
      class="h-7 inline-flex items-center gap-1 bg-ink-900 border border-ink-700 rounded-full pl-3 pr-1 text-xs text-slate-400 {spreadEnabled ? '' : 'opacity-50'}"
      title={spreadEnabled
        ? "Even spread: N frames taken evenly through the story (by source, then page or frame), " +
          "the closest match from each stretch.\n" +
          "Select N to review or export them; select the others to Delete them and trim to N.\n" +
          "Unscored (hand-added) frames are never picked or removed."
        : "Pick one character's chip first: the spread is per character."}
    >
      <span>spread</span>
      <input
        type="number"
        step="1"
        min="1"
        placeholder="500"
        bind:value={spreadN}
        disabled={!spreadEnabled}
        aria-label="Number of frames to keep in an even spread"
        class="w-14 bg-transparent border-0 outline-none text-slate-200 placeholder:text-slate-600 tabular-nums"
      />
      <button
        type="button"
        disabled={spreadKeep.length === 0}
        onclick={() => framesStore.selectOnly(spreadKeep)}
        title="Select the frames the spread keeps"
        class="h-5 px-2 rounded-full bg-ink-800 text-slate-200 hover:bg-ink-700 btn-disabled tabular-nums"
      >Select {spreadKeep.length.toLocaleString()}</button>
      <button
        type="button"
        disabled={spreadRest.length === 0}
        onclick={() => framesStore.selectOnly(spreadRest)}
        title="Select every other scored frame — Delete then trims this character to the spread"
        class="h-5 px-2 rounded-full bg-ink-800 text-slate-200 hover:bg-ink-700 btn-disabled tabular-nums"
      >Other {spreadRest.length.toLocaleString()}</button>
    </div>
  </div>
{/if}
