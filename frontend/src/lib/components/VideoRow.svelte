<script lang="ts">
  import * as api from "$lib/api";
  import type { WipePreview } from "$lib/types";
  import { colorForIndex } from "$lib/characterColors";
  import { projectsStore } from "$lib/stores/projects.svelte";
  import { jobsStore } from "$lib/stores/jobs.svelte";
  import { queueStore } from "$lib/stores/queue.svelte";
  import type { Source } from "$lib/types";
  import ConfirmWipeModal from "./ConfirmWipeModal.svelte";
  import PipelineRunner from "./PipelineRunner.svelte";
  import RefStrip from "./RefStrip.svelte";
  import { usableRefCount } from "$lib/refCount";
  import SegmentEditorModal from "./SegmentEditorModal.svelte";
  import { isPageSource, pagesLabel } from "$lib/sourceKind";

  type Props = {
    source: Source;
    sourceIdx: number;
  };
  const { source, sourceIdx }: Props = $props();

  // Every character with at least one ref shows up in the per-video strip
  // section so the user can opt refs in/out for any character without
  // first switching the active chip. Characters with zero refs are dropped
  // because there's nothing to toggle and the pipeline wouldn't process
  // them for this video anyway.
  let characters = $derived(
    (projectsStore.active?.characters ?? []).filter((c) => c.refs.length > 0),
  );

  // When set, the confirmation modal renders. Cancel clears it; confirm
  // calls the underlying action and clears it.
  let pendingAction = $state<{
    kind: "Extract" | "Re-process";
    preview: WipePreview;
  } | null>(null);

  // The Extract / Re-process pipeline runs across every character that has
  // refs, not just the chip currently selected up top. So the buttons gate
  // on whether *any* character has *any* active ref for this video —
  // selecting a different chip in the strip never makes the buttons appear
  // or disappear. activeRefs below is the across-characters total used for
  // the gate; the per-character `activeCount` shown next to each strip
  // serves the "did I leave Mio with no refs?" visibility need.
  let activeRefs = $derived.by(() => {
    let total = 0;
    for (const c of projectsStore.active?.characters ?? []) {
      const excluded = source.excluded_refs[c.slug] ?? [];
      total += usableRefCount(c.refs, excluded);
    }
    return total;
  });

  let busy = $state(false);
  let thumbBroken = $state(false);
  // Segment-editor modal lifecycle. Only the row that opened it owns the
  // boolean — the modal closes itself by calling onClose, which flips this
  // back to false and triggers a project reload so the row's segment-count
  // label and extraction_cache flag refresh.
  let editingSegments = $state(false);

  /** Fetch the wipe preview, then either short-circuit straight to the
   *  job submission (no kept frames will be wiped) or open the
   *  confirmation modal. Rejected samples are ignored when deciding
   *  whether to prompt — they're diagnostic, not curation, and a
   *  popup that says "we'll delete some rejected samples" would just
   *  be friction with no upside. */
  function keptFramesToWipe(preview: WipePreview): number {
    return Object.values(preview.to_wipe.by_character).reduce(
      (a, b) => a + b, 0,
    );
  }

  async function run() {
    const slug = projectsStore.active?.slug;
    if (!slug || busy) return;
    busy = true;
    try {
      const preview = await api.sourceWipePreview(slug, sourceIdx);
      if (keptFramesToWipe(preview) === 0) {
        await submitExtract(slug);
      } else {
        pendingAction = { kind: "Extract", preview };
      }
    } finally {
      busy = false;
    }
  }

  async function rerun() {
    const slug = projectsStore.active?.slug;
    if (!slug || busy) return;
    busy = true;
    try {
      const preview = await api.sourceWipePreview(slug, sourceIdx);
      if (keptFramesToWipe(preview) === 0) {
        await submitRerun(slug);
      } else {
        pendingAction = { kind: "Re-process", preview };
      }
    } finally {
      busy = false;
    }
  }

  async function submitExtract(slug: string) {
    const { job_id } = await api.extractSource(slug, sourceIdx);
    jobsStore.seedPending({ job_id, project: slug, source_idx: sourceIdx, kind: "extract" });
  }

  async function submitRerun(slug: string) {
    const { job_id } = await api.rerunSource(slug, sourceIdx);
    jobsStore.seedPending({ job_id, project: slug, source_idx: sourceIdx, kind: "rerun" });
  }

  async function confirmPending() {
    const action = pendingAction;
    pendingAction = null;
    const slug = projectsStore.active?.slug;
    if (!slug || !action) return;
    busy = true;
    try {
      if (action.kind === "Extract") await submitExtract(slug);
      else await submitRerun(slug);
    } finally {
      busy = false;
    }
  }

  function cancelPending() {
    pendingAction = null;
  }

  async function remove() {
    if (!confirm(`Remove ${source.path.split("/").pop()} from project?`)) return;
    const slug = projectsStore.active?.slug;
    if (!slug) return;
    await api.removeSource(slug, sourceIdx);
    if (projectsStore.active) await projectsStore.load(projectsStore.active.slug);
  }

  let basename = $derived(source.path.split("/").pop() ?? source.path);
  // Manga sources (page folders / .cbz) have no timeline: no segment editor.
  let isPages = $derived(isPageSource(source));
  let thumbUrl = $derived.by(() => {
    const slug = projectsStore.active?.slug;
    return slug ? api.sourceThumbnailUrl(slug, sourceIdx) : "";
  });
  let job = $derived.by(() => {
    const slug = projectsStore.active?.slug;
    return slug ? jobsStore.forSource(slug, sourceIdx) : null;
  });
  // A queue-level failure (status "failed") can land without any stage going
  // red — the job crashed before/around the pipeline body. Treat that as a
  // terminal state too, otherwise the row's buttons stay disabled forever on
  // stale "pending" stages.
  let jobFailed = $derived.by(() => {
    if (!job) return false;
    return queueStore.errorFor(job.job_id) !== null
      || job.stages.some((s) => s.status === "failed");
  });
  let pipelineActive = $derived.by(() => {
    if (!job) return false;
    return !job.stages.every((s) => s.status === "done") && !jobFailed;
  });
  let actionsDisabled = $derived(busy || pipelineActive);

  // ---- smart Extract / Re-process state ----
  // The buttons mean different things depending on the detection cache.
  // We render both at all times (so the user can always force the path
  // they want) but mute the redundant one and fence off the dangerous one
  // with a tooltip + disabled state.
  let cacheState = $derived(source.extraction_cache);

  /** Extract is the heavy "scan from scratch" pipeline. Disabled when
   *  there's a fresh cache and no scan-affecting threshold has changed
   *  — the user would just be paying the YOLO cost again for no reason. */
  let extractDisabled = $derived(
    actionsDisabled || activeRefs === 0 || cacheState === "current",
  );
  let extractTooltip = $derived(
    pipelineActive
      ? "Pipeline already running"
      : activeRefs === 0
        ? "Add or enable at least one reference image for any character"
        : cacheState === "current"
          ? "Already extracted with these scan settings — use Re-process to re-evaluate identification, frames, dedup, or tags"
          : cacheState === "stale"
            ? isPages
              ? "Pages or detection settings changed since last extract — Extract will rebuild the detection cache"
              : "Scene / detection / tracking settings changed since last extract — Extract will rebuild the detection cache"
            : isPages
              ? "Run the full pipeline: detect every figure on every page, identify, crop, and tag"
              : "Run the full pipeline: detect every character in every scene, track them, identify, crop, and tag",
  );
  /** Visual emphasis: primary when there's no cache OR cache went stale,
   *  muted when we'd rather the user click Re-process. */
  let extractPrimary = $derived(
    cacheState === "none" || cacheState === "stale",
  );

  /** Re-process replays identification/selection/crop/dedup/tag with
   *  the cached scenes + tracklets. Disabled when there's no cache. */
  let rerunDisabled = $derived(
    actionsDisabled || activeRefs === 0 || cacheState === "none",
  );
  let rerunTooltip = $derived(
    pipelineActive
      ? "Pipeline already running"
      : activeRefs === 0
        ? "Add or enable at least one reference image for any character"
        : cacheState === "none"
          ? "No detection cache yet — run Extract first to build it"
          : cacheState === "stale"
            ? "Detection cache is stale (scan settings changed) — Re-process will use the OLD detections; consider Extract instead"
            : "Quickly re-evaluate identification, frame selection, dedup, and tagging using the cached detections — typically under a minute",
  );
  let rerunPrimary = $derived(cacheState === "current");

  // ---- segments state for the row label ----
  let segmentCount = $derived(source.segments?.length ?? 0);
  let segmentTotalSeconds = $derived.by(() => {
    let total = 0;
    for (const s of source.segments ?? []) {
      total += Math.max(0, s.end_seconds - s.start_seconds);
    }
    return total;
  });
  function formatSecondsCompact(seconds: number): string {
    if (!Number.isFinite(seconds) || seconds <= 0) return "0:00";
    const total = Math.round(seconds);
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${m}:${s.toString().padStart(2, "0")}`;
  }
  let segmentsLabel = $derived(
    segmentCount === 0
      ? "Whole video"
      : `${segmentCount} segment${segmentCount === 1 ? "" : "s"} · ${formatSecondsCompact(segmentTotalSeconds)}`,
  );
</script>

<div
  class="bg-ink-900 border rounded-xl px-3 py-3 mb-2.5 flex flex-col gap-3
    {source.extracted ? 'border-emerald-500/70 hover:border-emerald-400' : 'border-ink-700 hover:border-ink-600'}"
  title={source.extracted ? 'Already extracted (frames on disk)' : ''}
>
<div class="grid grid-cols-[auto_1fr_auto_auto] gap-3 items-center">
  <!-- Thumbnail (left). Falls back to a play glyph if extraction fails.
       Clicking opens the segment editor modal — same action as the
       "Whole video / N segments" button in the action group below. -->
  <svelte:element
    this={isPages ? "div" : "button"}
    type={isPages ? undefined : "button"}
    role={isPages ? "img" : undefined}
    aria-label={isPages ? `${basename}, first page` : undefined}
    onclick={isPages ? undefined : () => (editingSegments = true)}
    title={isPages
      ? `Manga · ${pagesLabel(source.page_count)}`
      : segmentCount === 0
        ? "Open segment editor (currently processing the whole video)"
        : `Open segment editor (${segmentCount} segment${segmentCount === 1 ? "" : "s"} configured)`}
    class="relative w-24 h-14 rounded overflow-hidden bg-ink-950 border border-ink-800 flex-shrink-0 flex items-center justify-center hover:border-indigo-500 focus:border-indigo-500 focus:outline-none transition-colors group"
  >
    {#if thumbUrl && !thumbBroken}
      <img
        src={thumbUrl}
        alt={basename}
        loading="lazy"
        onerror={() => (thumbBroken = true)}
        class="w-full h-full object-cover"
      />
    {:else}
      <span class="text-slate-600 text-lg">{isPages ? "▤" : "▶"}</span>
    {/if}
    <!-- Segment-count badge: only shown when segments are configured, so
         videos still in "process whole" mode aren't visually noisier than
         before this feature shipped. -->
    {#if segmentCount > 0}
      <span
        class="absolute top-0.5 right-0.5 bg-indigo-500/90 text-white text-[10px] font-medium px-1 py-0.5 rounded leading-none tabular-nums"
        title="{segmentCount} segment{segmentCount === 1 ? '' : 's'} configured"
      >
        {segmentCount}
      </span>
    {/if}
    <!-- Edit hint on hover — keeps the thumbnail clean otherwise. -->
    {#if !isPages}
      <span
        class="absolute inset-0 bg-ink-950/60 opacity-0 group-hover:opacity-100 flex items-center justify-center text-[10px] text-slate-100 font-medium transition-opacity pointer-events-none"
      >Edit segments</span>
    {/if}
  </svelte:element>

  <!-- Center column: title + per-character ref strips. The active pipeline
       (when a job is running or just finished) renders as its own row
       below this grid so the 7-stage strip never has to share horizontal
       space with the action buttons — that was where it would wrap and
       visually overflow into the buttons column. -->
  <div class="min-w-0 flex flex-col gap-1.5">
    <div class="flex items-center gap-2 min-w-0">
      <span class="text-sm text-slate-200 font-medium truncate" title={source.path}>{basename}</span>
    </div>
    <!-- One labeled strip per character with refs. The label carries the
         character's palette dot so the row's strips line up visually
         with the chip up top and the FrameThumb badges in the Frames
         tab. The index is sourced from the project's full character
         list (not the filtered `characters` derivation) so colors stay
         consistent even when some characters are skipped for having
         zero refs. -->
    {#each characters as c (c.slug)}
      {@const fullIdx = projectsStore.active?.characters.findIndex((x) => x.slug === c.slug) ?? 0}
      {@const color = colorForIndex(fullIdx)}
      {@const excluded = source.excluded_refs[c.slug] ?? []}
      {@const activeCount = usableRefCount(c.refs, excluded)}
      <div class="flex items-center gap-2 min-w-0 flex-wrap">
        <span class="inline-flex items-center gap-1.5 text-[11px] text-slate-400 min-w-[5.5rem]">
          <span
            class="w-2 h-2 rounded-full flex-shrink-0 {color.dot}"
            aria-hidden="true"
          ></span>
          <span class="truncate" title={c.name}>{c.name}</span>
          <span class="text-slate-500 tabular-nums text-[10px]">
            {activeCount}/{c.refs.length}
          </span>
        </span>
        <RefStrip
          sourceIdx={sourceIdx}
          characterSlug={c.slug}
          refPaths={c.refs.map((r) => r.path)}
          missingPaths={c.refs.filter((r) => r.missing).map((r) => r.path)}
          excluded={excluded}
          activeRingRgba={color.ring}
        />
      </div>
    {/each}
  </div>

  <div class="flex gap-1.5">
    <!-- Segments-mode button: same trigger as clicking the thumbnail.
         Reads at-a-glance: "Whole video" (default) vs "2 segments · 3:15".
         Indigo-tinted when segments are active so the user can spot at a
         glance which rows are time-restricted. -->
    {#if isPages}
      <!-- Manga: every page is scanned, so there is nothing to restrict. -->
      <span
        class="px-2.5 py-1.5 text-xs rounded inline-flex items-center gap-1 border bg-ink-800 text-slate-400 border-ink-700"
        title="Manga source — every page is scanned"
      >
        <span class="text-[14px] leading-none">▤</span>
        <span class="tabular-nums">{pagesLabel(source.page_count)}</span>
      </span>
    {:else}
    <button
      type="button"
      onclick={() => (editingSegments = true)}
      title={segmentCount === 0
        ? "Pick specific time ranges to process instead of the whole video"
        : `${segmentCount} time range${segmentCount === 1 ? '' : 's'} configured — click to edit`}
      class="px-2.5 py-1.5 text-xs rounded inline-flex items-center gap-1 border
        {segmentCount > 0
          ? 'bg-indigo-500/15 border-indigo-500/50 text-indigo-200 hover:bg-indigo-500/25'
          : 'bg-ink-800 hover:bg-ink-700 text-slate-400 border-ink-700'}"
    >
      <span class="text-[14px] leading-none">⏱</span>
      <span class="tabular-nums">{segmentsLabel}</span>
    </button>
    {/if}
    <button
      type="button"
      onclick={run}
      disabled={extractDisabled}
      title={extractTooltip}
      class="px-3 py-1.5 text-xs rounded inline-flex items-center gap-1
        btn-disabled
        {extractPrimary
          ? 'gradient-accent text-white shadow-[0_2px_8px_rgba(99,102,241,0.3)]'
          : 'bg-ink-800 hover:bg-ink-700 text-slate-300 border border-ink-700'}"
    >
      Extract{#if cacheState === "stale"}
        <!-- Subtle warning glyph: the existing detection cache no longer
             reflects the current scene/detect/track settings. Click to
             rebuild from scratch. -->
        <span aria-hidden="true" class="text-amber-300" title="Scan settings changed since last extract">!</span>
      {/if}
    </button>
    <button
      type="button"
      onclick={rerun}
      disabled={rerunDisabled}
      title={rerunTooltip}
      class="px-3 py-1.5 text-xs rounded inline-flex items-center btn-disabled
        {rerunPrimary
          ? 'gradient-accent text-white shadow-[0_2px_8px_rgba(99,102,241,0.3)]'
          : 'bg-ink-800 hover:bg-ink-700 text-slate-300 border border-ink-700'}"
    >Re-process</button>
  </div>
  <button
    type="button"
    onclick={remove}
    disabled={actionsDisabled}
    title={pipelineActive ? "Pipeline running — wait for it to finish" : "Remove from project"}
    class="text-slate-600 hover:text-red-400 text-xs px-2 py-1 disabled:opacity-30 disabled:cursor-not-allowed disabled:hover:text-slate-600"
  >✕</button>
</div>

{#if job}
  <!-- Full-width pipeline strip. Lives on its own row so the 7-stage
       progress box has room to lay out horizontally without bleeding
       into the action buttons on narrower viewports. -->
  <div class="min-w-0">
    <PipelineRunner {job} error={queueStore.errorFor(job.job_id)} />
  </div>
{/if}
</div>

{#if pendingAction}
  <ConfirmWipeModal
    preview={pendingAction.preview}
    action={pendingAction.kind}
    onconfirm={confirmPending}
    oncancel={cancelPending}
  />
{/if}

{#if editingSegments && !isPages}
  <SegmentEditorModal
    {source}
    {sourceIdx}
    onClose={async () => {
      editingSegments = false;
      // Reload project so the updated segments/extraction_cache flow
      // back into this row's derived state without a hard refresh.
      const slug = projectsStore.active?.slug;
      if (slug) await projectsStore.load(slug);
    }}
  />
{/if}
