<script lang="ts">
  import { framesStore } from "$lib/stores/frames.svelte";
  import { projectsStore } from "$lib/stores/projects.svelte";
  import { viewStore } from "$lib/stores/view.svelte";
  import ActionBar from "./ActionBar.svelte";
  import CharacterStrip from "./CharacterStrip.svelte";
  import DensitySlider from "./DensitySlider.svelte";
  import ProjectPills from "./ProjectPills.svelte";
  import QueuePill from "./QueuePill.svelte";
  import SelectionPill from "./SelectionPill.svelte";
  import ViewTabs from "./ViewTabs.svelte";

  type Props = {
    onopenRegex: () => void;
    onopenTriggerCheck: () => void;
    onopenCreate: () => void;
    onopenDelete: () => void;
  };
  const {
    onopenRegex,
    onopenTriggerCheck,
    onopenCreate,
    onopenDelete,
  }: Props = $props();

  // Character filter chips appear in the top bar (next to project pills)
  // when the user is on the Frames tab and the project has more than one
  // character. Single-character workflows render the top bar exactly as
  // before this change so the legacy UX is preserved.
  let showCharacterFilter = $derived(
    viewStore.tab === "frames"
      && (projectsStore.active?.characters.length ?? 0) > 1,
  );

  /** Pseudo-chips in front of the real characters: "All" (no filter) and
   *  "Unsorted" (server sentinel for orphan rows). The "Unsorted" chip only
   *  appears when the project actually has orphan frames — `unsortedTotal` is
   *  refreshed on every grid fetch. */
  let leadingChips = $derived(
    framesStore.unsortedTotal > 0
      ? [
          { key: "all", label: "All" },
          { key: "unsorted", label: "Unsorted" },
        ]
      : [{ key: "all", label: "All" }],
  );

  // If the user was sitting on the "Unsorted" filter and the last orphan
  // frame just left (moved/deleted), the chip disappears — fall back to "All"
  // so the grid isn't stranded on an empty, unselectable filter.
  $effect(() => {
    if (framesStore.unsortedTotal === 0 && viewStore.characterFilter === "unsorted") {
      viewStore.characterFilter = "all";
    }
  });

  // Chip counts: every character's kept frames, plus All and Unsorted.
  let frameCounts = $derived.by(() => {
    const totals = framesStore.characterTotals;
    const all = Object.values(totals).reduce((a, b) => a + b, 0) + framesStore.unsortedTotal;
    return { ...totals, all, unsorted: framesStore.unsortedTotal };
  });

  function selectCharacterFilter(key: string) {
    viewStore.characterFilter = key;
  }
</script>

<!-- Top bar. Row one: project pills on the left, the controls (frame
     actions, view tabs, density, queue) at the right edge. In the Frames tab
     of a multi-character project, the character filter chips take a full-
     width row of their own underneath, so however many characters there
     are, they never move the controls. On windows too narrow for the pills
     and the controls together, the controls wrap below the pills. -->
<header class="sticky top-0 z-30 px-4 py-3 bg-ink-950/95 backdrop-blur-sm border-b border-ink-700">
  <div class="flex flex-wrap items-center gap-x-3 gap-y-2 bg-ink-950 border border-ink-700 rounded-xl px-4 py-2.5 shadow-md">
    <ProjectPills {onopenCreate} {onopenDelete} />

    <!-- Right cluster: action bar + view tabs + density + queue pill, kept
         at the right edge. It can still wrap inside itself on narrow windows
         rather than overflow. -->
    <div class="flex flex-wrap items-center gap-x-3 gap-y-2 justify-end ml-auto">
      <ActionBar {onopenTriggerCheck} />
      <ViewTabs />
      <DensitySlider />
      <!-- Grid fit toggle, paired with the density slider. Off = thumbnails
           crop to fill the tile (object-cover); on = whole image fits inside
           with black bars (object-contain), never cropped. -->
      <button
        type="button"
        onclick={() => (viewStore.fitContain = !viewStore.fitContain)}
        aria-label="Toggle image fit"
        aria-pressed={viewStore.fitContain}
        title={viewStore.fitContain
          ? "Fit: whole image shown with black bars — click to crop-fill tiles"
          : "Fill: thumbnails cropped to the tile — click to fit the whole image"}
        class="w-7 h-7 inline-flex items-center justify-center rounded-full border transition-colors
          {viewStore.fitContain
            ? 'gradient-accent text-white border-white/10 shadow-[0_2px_8px_rgba(99,102,241,0.35)]'
            : 'bg-ink-900 border-ink-700 text-slate-400 hover:bg-ink-800 hover:text-slate-200'}"
      >
        <svg
          viewBox="0 0 24 24" class="w-4 h-4"
          fill="none" stroke="currentColor" stroke-width="2"
          stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"
        >
          <rect x="3" y="3" width="18" height="18" rx="2" />
          <rect x="3" y="8.5" width="18" height="7" rx="1" fill="currentColor" stroke="none" opacity="0.55" />
        </svg>
      </button>
      <QueuePill />
    </div>

    {#if showCharacterFilter}
      <!-- Character filter chips: their own full-width row (basis-full),
           wrapping chip by chip. -->
      <div class="basis-full min-w-0">
        <CharacterStrip
          leadingChips={leadingChips}
          activeKey={viewStore.characterFilter}
          onselect={selectCharacterFilter}
          {frameCounts}
        />
      </div>
    {/if}
  </div>
  <!-- Selection actions float on the header's bottom edge, out of the
       flex rows above, so appearing never moves a control or the grid. -->
  <div class="absolute top-full left-1/2 -translate-x-1/2 -translate-y-1/2 z-40 w-max max-w-[calc(100vw-2rem)]">
    <SelectionPill {onopenRegex} />
  </div>
</header>
