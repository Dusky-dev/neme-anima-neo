<script lang="ts">
  import * as api from "$lib/api";
  import type { BatchInfo, WipePreview } from "$lib/types";
  import { focusTrap } from "$lib/actions/focusTrap";
  import { jobsStore } from "$lib/stores/jobs.svelte";
  import { projectsStore } from "$lib/stores/projects.svelte";
  import { queueStore } from "$lib/stores/queue.svelte";
  import { toasts } from "$lib/stores/toasts.svelte";
  import PipelineRunner from "./PipelineRunner.svelte";

  // "Process all" runs the stage-major batch: detection for every video,
  // then identification for every video, then tagging — one model family on
  // the GPU at a time, resumable after a crash. Sources whose detection
  // cache is current skip straight to identification (same as Re-process).

  type Row = {
    idx: number;
    name: string;
    preview: WipePreview;
    keptToWipe: number;
    include: boolean;
  };

  let info = $state<BatchInfo | null>(null);
  let busy = $state(false);
  // Confirmation modal: only rendered when at least one selected source
  // would lose kept frames. Those rows start unchecked — the user has to
  // opt each one in, mirroring the per-video wipe confirmation.
  let confirmRows = $state<Row[] | null>(null);
  let cleanIndices = $state<number[]>([]);

  let slug = $derived(projectsStore.active?.slug ?? null);
  let job = $derived(slug ? jobsStore.latestBatch(slug) : null);
  let jobError = $derived(job ? queueStore.errorFor(job.job_id) : null);
  let queueItem = $derived(
    job ? queueStore.items.find((i) => i.job_id === job.job_id) ?? null : null,
  );
  // The queue item's status is authoritative: a cancelled batch leaves its
  // later stages "pending" forever, so deriving activity from stages alone
  // would keep the panel locked until a reload. Stages are only the
  // fallback for the moment between submit and the first queue.update.
  let jobActive = $derived.by(() => {
    if (!job) return false;
    if (queueItem) return queueItem.status === "pending" || queueItem.status === "running";
    // Not in the queue: either the first queue.update hasn't landed yet, or
    // the server restarted and the job is gone. The batch endpoint knows.
    if (info) return info.active_job_id === job.job_id;
    if (jobError) return false;
    return !job.stages.every((s) => s.status === "done")
      && !job.stages.some((s) => s.status === "failed");
  });
  let batchBusy = $derived(busy || jobActive || !!info?.active_job_id);

  /** Same "has at least one active ref across characters" gate VideoRow uses. */
  function hasActiveRefs(idx: number): boolean {
    const p = projectsStore.active;
    if (!p) return false;
    const src = p.sources[idx];
    let total = 0;
    for (const c of p.characters) {
      total += c.refs.length - (src.excluded_refs[c.slug] ?? []).length;
    }
    return total > 0;
  }

  function keptFramesToWipe(preview: WipePreview): number {
    return Object.values(preview.to_wipe.by_character).reduce((a, b) => a + b, 0);
  }

  async function refresh() {
    if (!slug) {
      info = null;
      return;
    }
    try {
      info = await api.getBatch(slug);
    } catch {
      info = null;
    }
  }

  // Reload on project switch, and whenever the event socket (re)opens —
  // after a server restart the saved batch is the only record left.
  $effect(() => {
    void slug;
    if (queueStore.status === "open") void refresh();
  });

  // When the batch job reaches a terminal state, refresh the saved batch
  // state (failed videos, resumability) and the project (cache badges).
  let lastTerminal = $state<string | null>(null);
  $effect(() => {
    if (!job || jobActive) return;
    const key = `${job.job_id}:${queueItem?.status ?? ""}:${jobError ?? ""}:${job.stages.map((s) => s.status).join()}`;
    if (key === lastTerminal) return;
    lastTerminal = key;
    void refresh();
    if (slug) void projectsStore.load(slug);
  });

  async function start() {
    const p = projectsStore.active;
    if (!p || batchBusy) return;
    const eligible = p.sources.map((_, i) => i).filter(hasActiveRefs);
    if (eligible.length === 0) {
      toasts.info("No video has an active reference image.");
      return;
    }
    if (info?.resumable && !confirm(
      "An interrupted batch is saved for this project. Starting a new batch "
      + "discards its progress (frames already written stay). Continue?",
    )) return;
    busy = true;
    try {
      const previews = await Promise.all(
        eligible.map((i) => api.sourceWipePreview(p.slug, i)),
      );
      const rows: Row[] = [];
      const clean: number[] = [];
      previews.forEach((preview, k) => {
        const idx = eligible[k];
        const kept = keptFramesToWipe(preview);
        if (kept === 0) clean.push(idx);
        else rows.push({
          idx,
          name: p.sources[idx].path.split("/").pop() ?? p.sources[idx].path,
          preview,
          keptToWipe: kept,
          include: false,
        });
      });
      if (rows.length === 0) {
        await submit(clean);
      } else {
        cleanIndices = clean;
        confirmRows = rows;
      }
    } finally {
      busy = false;
    }
  }

  async function submit(indices: number[]) {
    if (!slug) return;
    if (indices.length === 0) {
      toasts.info("Nothing selected — no batch started.");
      return;
    }
    const { job_id } = await api.extractBatch(slug, indices.sort((a, b) => a - b));
    jobsStore.seedPending({ job_id, project: slug, source_idx: null, kind: "extract_batch" });
    await refresh();
  }

  async function confirmStart() {
    const rows = confirmRows ?? [];
    confirmRows = null;
    busy = true;
    try {
      await submit([...cleanIndices, ...rows.filter((r) => r.include).map((r) => r.idx)]);
    } finally {
      busy = false;
    }
  }

  async function resume() {
    if (!slug || batchBusy) return;
    busy = true;
    try {
      const { job_id } = await api.resumeBatch(slug);
      jobsStore.seedPending({ job_id, project: slug, source_idx: null, kind: "extract_batch" });
      await refresh();
    } finally {
      busy = false;
    }
  }

  async function discard() {
    if (!slug || batchBusy) return;
    if (!confirm("Forget the interrupted batch? Frames it already wrote stay.")) return;
    await api.discardBatch(slug);
    await refresh();
  }

  const PHASE_LABEL: Record<string, string> = {
    scan: "detection",
    identify: "identification",
    awaiting_tag: "the review pause before tagging",
    tag: "tagging",
    done: "done",
  };

  let saved = $derived(info?.state ?? null);
  let failedEntries = $derived(Object.entries(saved?.failed ?? {}));
</script>

{#if projectsStore.active && projectsStore.active.sources.length > 1}
  <div class="bg-ink-900 border border-ink-700 rounded-xl px-4 py-3 mb-3">
    <div class="flex items-center gap-3">
      <div class="flex-1 min-w-0">
        <p class="text-slate-200 text-sm font-medium">Process all videos</p>
        <p class="text-slate-500 text-xs mt-0.5">
          Detects every video, then identifies every video, then tags — one model on
          the GPU at a time. Survives crashes: resume picks up where it stopped.
        </p>
      </div>
      <button
        type="button"
        onclick={start}
        disabled={batchBusy}
        title={batchBusy ? "A batch is already queued or running" : "Run the batch over every video with active refs"}
        class="px-3 py-1.5 text-xs rounded gradient-accent text-white shadow-[0_2px_8px_rgba(99,102,241,0.3)] disabled:opacity-50 flex-shrink-0"
      >{busy ? "Checking…" : "Process all"}</button>
    </div>

    {#if info?.resumable && saved && !jobActive}
      <div class="mt-3 flex items-center gap-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2">
        <p class="flex-1 text-xs text-amber-200">
          Interrupted batch ({saved.stems.length} videos) stopped during
          {PHASE_LABEL[saved.phase] ?? saved.phase} —
          {saved.counts.scan} scanned · {saved.counts.identify} identified · {saved.counts.tag} tagged.
        </p>
        <button
          type="button"
          onclick={resume}
          disabled={batchBusy}
          class="px-3 py-1 text-xs rounded bg-amber-500/20 hover:bg-amber-500/30 text-amber-100 border border-amber-500/40 disabled:opacity-50"
        >Resume batch</button>
        <button
          type="button"
          onclick={discard}
          disabled={batchBusy}
          title="Forget this batch; frames it already wrote stay"
          class="px-2 py-1 text-xs rounded text-amber-200/80 hover:text-amber-100 disabled:opacity-50"
        >Discard</button>
      </div>
    {/if}

    {#if job}
      <div class="mt-3">
        <PipelineRunner {job} error={jobError} />
      </div>
    {/if}

    {#if !jobActive && failedEntries.length > 0}
      <div class="mt-2 text-xs text-red-300">
        <p class="mb-1">{failedEntries.length} video{failedEntries.length === 1 ? "" : "s"} failed in the last batch:</p>
        <ul class="pl-4">
          {#each failedEntries as [stem, err] (stem)}
            <li class="list-disc"><span class="font-mono">{stem}</span> — {err}</li>
          {/each}
        </ul>
      </div>
    {/if}
  </div>
{/if}

{#if confirmRows}
  <div
    class="fixed inset-0 z-50 flex items-center justify-center bg-ink-950/70 backdrop-blur-sm"
    role="presentation"
    onclick={() => (confirmRows = null)}
    onkeydown={(e) => { if (e.key === "Escape") confirmRows = null; }}
  >
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-batch-title"
      tabindex="-1"
      use:focusTrap={{ onEscape: () => (confirmRows = null) }}
      class="bg-ink-900 border border-ink-700 rounded-xl shadow-2xl p-5 max-w-lg w-full mx-4"
      onclick={(e) => e.stopPropagation()}
      onkeydown={(e) => e.stopPropagation()}
    >
      <h2 id="confirm-batch-title" class="text-base font-semibold text-slate-100 mb-1">
        Some videos already have kept frames
      </h2>
      <p class="text-xs text-slate-500 mb-3">
        Processing a video replaces its kept frames for characters with active
        references. These are left out unless you tick them.
        {cleanIndices.length} other video{cleanIndices.length === 1 ? "" : "s"} will be processed.
      </p>
      <ul class="space-y-1.5 max-h-72 overflow-y-auto text-sm">
        {#each confirmRows as row (row.idx)}
          <li>
            <label class="flex items-center gap-2 text-slate-300">
              <input type="checkbox" bind:checked={row.include} />
              <span class="flex-1 truncate font-mono text-xs">{row.name}</span>
              <span class="text-amber-400 text-xs">
                replaces {row.keptToWipe} frame{row.keptToWipe === 1 ? "" : "s"}
              </span>
            </label>
          </li>
        {/each}
      </ul>
      <div class="flex justify-end gap-2 mt-5">
        <button
          type="button"
          onclick={() => (confirmRows = null)}
          class="px-3 py-1.5 text-xs rounded bg-ink-800 hover:bg-ink-700 text-slate-300 border border-ink-700"
        >Cancel</button>
        <button
          type="button"
          onclick={confirmStart}
          class="px-3 py-1.5 text-xs rounded gradient-accent text-white shadow-[0_2px_8px_rgba(99,102,241,0.3)]"
        >Start batch</button>
      </div>
    </div>
  </div>
{/if}
