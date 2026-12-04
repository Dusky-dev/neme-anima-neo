<script lang="ts">
  import ConfirmationDialog from "./ConfirmationDialog.svelte";
  import { unsaved } from "$lib/stores/unsaved.svelte";

  let labels = $derived(unsaved.dirtyGuards().map((g) => g.label).join(" and "));
</script>

{#if unsaved.pending}
  <ConfirmationDialog
    title="Save your changes?"
    titleId="unsaved-settings-title"
    oncancel={() => unsaved.cancel()}
  >
    <p class="text-xs text-slate-500 mb-4">
      You have unapplied changes to {labels || "settings"}. Save them before
      leaving, or discard them?
    </p>

    {#snippet footer()}
      <button
        type="button"
        onclick={() => unsaved.cancel()}
        class="px-3 py-1.5 text-xs rounded bg-ink-800 hover:bg-ink-700 text-slate-300 border border-ink-700"
      >Cancel</button>
      <button
        type="button"
        onclick={() => unsaved.discard()}
        class="px-3 py-1.5 text-xs rounded bg-red-600 hover:bg-red-500 text-white"
      >Discard</button>
      <button
        type="button"
        onclick={() => unsaved.save()}
        disabled={unsaved.saving}
        class="px-3 py-1.5 text-xs rounded gradient-accent text-white disabled:opacity-50"
      >{unsaved.saving ? "Saving…" : "Save"}</button>
    {/snippet}
  </ConfirmationDialog>
{/if}
