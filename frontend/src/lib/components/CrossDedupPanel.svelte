<script lang="ts">
  import * as api from "$lib/api";
  import type { CrossDedupInfo } from "$lib/types";
  import { jobsStore } from "$lib/stores/jobs.svelte";
  import { projectsStore } from "$lib/stores/projects.svelte";
  import { queueStore } from "$lib/stores/queue.svelte";
  import { toasts } from "$lib/stores/toasts.svelte";
  import PipelineRunner from "./PipelineRunner.svelte";

  // "Duplicates across videos": the per-video dedup never compares two
  // different videos, so a shot repeated across episodes (OP/ED, recaps)
  // stays once per episode. Scanning embeds every kept crop (CCIP, cached)
  // and lists cross-video duplicate groups; nothing moves until Remove.

  const SHOWN_GROUPS = 12;

  let info = $state<CrossDedupInfo | null>(null);
  let busy = $state(false);
  let showAll = $state(false);

  let slug = $derived(projectsStore.active?.slug ?? null);
  let job = $derived(slug ? jobsStore.latestBatch(slug, "dedup_all") : null);
  let jobError = $derived(job ? queueStore.errorFor(job.job_id) : null);
  let queueItem = $derived(
    job ? queueStore.items.find((i) => i.job_id === job.job_id) ?? null : null,
  );
  let jobActive = $derived.by(() => {
    if (!job) return false;
    if (queueItem) return queueItem.status === "pending" || queueItem.status === "running";
    if (info) return info.active_job_id === job.job_id;
    if (jobError) return false;
    return !job.stages.every((s) => s.status === "done")
      && !job.stages.some((s) => s.status === "failed");
  });
  let scanBusy = $derived(busy || jobActive || !!info?.active_job_id);
  let preview = $derived(info?.preview ?? null);
  let groups = $derived(preview ? (showAll ? preview.groups : preview.groups.slice(0, SHOWN_GROUPS)) : []);

  async function refresh() {
    if (!slug) {
      info = null;
      return;
    }
    try {
      info = await api.getCrossDedup(slug);
    } catch {
      info = null;
    }
  }

  $effect(() => {
    void slug;
    if (queueStore.status === "open") void refresh();
  });

  // Re-read the preview when the scan job reaches a terminal state.
  let lastTerminal = $state<string | null>(null);
  $effect(() => {
    if (!job || jobActive) return;
    const key = `${job.job_id}:${queueItem?.status ?? ""}:${jobError ?? ""}:${job.stages.map((s) => s.status).join()}`;
    if (key === lastTerminal) return;
    lastTerminal = key;
    void refresh();
  });

  async function scan() {
    if (!slug || scanBusy) return;
    busy = true;
    try {
      const { job_id } = await api.scanCrossDedup(slug);
      jobsStore.seedPending({ job_id, project: slug, source_idx: null, kind: "dedup_all" });
      showAll = false;
      await refresh();
    } catch (e) {
      toasts.error(String(e));
    } finally {
      busy = false;
    }
  }

  async function apply() {
    if (!slug || !info?.preview || scanBusy) return;
    const n = info.still_kept;
    const fate = {
      rejected: "They move to rejected/ and can be restored from there.",
      rejected_auto_delete:
        "They move to rejected/, but this project deletes rejected frames the next time "
        + "their video is processed (Settings → auto-delete rejected).",
      deleted: "They are DELETED (Settings → Dedup → move to rejected is off) — this can't be undone.",
    }[info.removal];
    const crops = info.crops_lost
      ? ` ${info.crops_lost} of them have a hand-made crop, which is deleted (crops aren't kept in rejected/).`
      : "";
    if (!confirm(
      `Remove ${n} duplicate frame${n === 1 ? "" : "s"}? Each group keeps one frame. ${fate}${crops}`,
    )) return;
    busy = true;
    try {
      const r = await api.applyCrossDedup(slug);
      toasts.success(
        `Removed ${r.removed} duplicate${r.removed === 1 ? "" : "s"}`
        + (r.skipped_groups ? ` · ${r.skipped_groups} group(s) skipped (their kept frame is gone)` : ""),
      );
      await refresh();
      await projectsStore.load(slug);
    } catch (e) {
      toasts.error(String(e));
    } finally {
      busy = false;
    }
  }

  async function discard() {
    if (!slug) return;
    await api.discardCrossDedup(slug);
    await refresh();
  }

  const stemOf = (png: string) => png.replace(/\.png$/, "");
  const videoOf = (png: string) => png.split("__")[0];
</script>

{#if projectsStore.active && projectsStore.active.sources.length > 1}
  <div class="bg-ink-900 border border-ink-700 rounded-xl px-4 py-3 mb-3">
    <div class="flex items-center gap-3">
      <div class="flex-1 min-w-0">
        <p class="text-slate-200 text-sm font-medium">Duplicates across videos</p>
        <p class="text-slate-500 text-xs mt-0.5">
          Finds the same shot kept from different videos (OP/ED, recaps, reused animation)
          and keeps the best copy. Shows what it found before removing anything.
        </p>
      </div>
      <button
        type="button"
        onclick={scan}
        disabled={scanBusy}
        title={scanBusy ? "A scan is already queued or running" : "Compare kept frames of every video"}
        class="px-3 py-1.5 text-xs rounded bg-ink-800 hover:bg-ink-700 text-slate-200 border border-ink-700 disabled:opacity-50 flex-shrink-0"
      >Scan</button>
    </div>

    {#if job && (jobActive || jobError)}
      <div class="mt-3">
        <PipelineRunner {job} error={jobError} />
      </div>
    {/if}

    {#if preview && !jobActive}
      <div class="mt-3 rounded-lg border border-ink-700 bg-ink-950/40 px-3 py-2">
        {#if preview.drop_count === 0}
          <p class="text-xs text-slate-400">
            No duplicates across videos among {preview.inspected} kept frames.
          </p>
          <div class="flex justify-end mt-1">
            <button type="button" onclick={discard} class="text-xs text-slate-500 hover:text-slate-300">Dismiss</button>
          </div>
        {:else}
          <div class="flex items-center gap-3">
            <p class="flex-1 text-xs text-slate-300">
              {preview.drop_count} duplicate{preview.drop_count === 1 ? "" : "s"} in
              {preview.groups.length} group{preview.groups.length === 1 ? "" : "s"}
              (largest: {preview.largest_group} frames) among {preview.inspected} kept frames.
              {#if info && info.still_kept !== preview.drop_count}
                <span class="text-amber-300">{info.still_kept} still in kept/.</span>
              {/if}
            </p>
            <button
              type="button"
              onclick={apply}
              disabled={scanBusy || !info?.still_kept}
              class="px-3 py-1 text-xs rounded gradient-accent text-white disabled:opacity-50"
            >Remove {info?.still_kept ?? 0}</button>
            <button
              type="button"
              onclick={discard}
              disabled={busy}
              class="px-2 py-1 text-xs rounded text-slate-400 hover:text-slate-200"
            >Discard</button>
          </div>
          <ul class="mt-2 space-y-2 max-h-96 overflow-y-auto">
            {#each groups as g, gi (gi)}
              <li class="flex items-center gap-2 flex-wrap">
                <figure class="text-center">
                  <img
                    src={api.frameImageUrl(slug ?? "", stemOf(g.keeper))}
                    alt="kept"
                    loading="lazy"
                    class="h-16 w-16 object-cover rounded ring-2 ring-emerald-500/70"
                  />
                  <figcaption class="text-[10px] text-emerald-300 font-mono truncate w-16">{videoOf(g.keeper)}</figcaption>
                </figure>
                {#each g.drops as d (d.name)}
                  <figure class="text-center opacity-80" title={`CCIP distance ${d.distance.toFixed(4)}`}>
                    <img
                      src={api.frameImageUrl(slug ?? "", stemOf(d.name))}
                      alt="duplicate"
                      loading="lazy"
                      class="h-16 w-16 object-cover rounded ring-1 ring-red-500/60"
                    />
                    <figcaption class="text-[10px] text-red-300 font-mono truncate w-16">{videoOf(d.name)}</figcaption>
                  </figure>
                {/each}
                {#if g.character !== "default"}
                  <span class="text-[10px] text-slate-500">{g.character}</span>
                {/if}
              </li>
            {/each}
          </ul>
          {#if preview.groups.length > SHOWN_GROUPS}
            <button
              type="button"
              onclick={() => (showAll = !showAll)}
              class="mt-1 text-xs text-slate-500 hover:text-slate-300 underline"
            >{showAll ? "Show fewer" : `Show all ${preview.groups.length} groups`}</button>
          {/if}
          <p class="mt-1 text-[10px] text-slate-500">
            Green = kept, red = removed. Loosest matches first — check the top groups.
            Threshold {preview.threshold} (Settings → Dedup).
          </p>
        {/if}
      </div>
    {/if}
  </div>
{/if}
