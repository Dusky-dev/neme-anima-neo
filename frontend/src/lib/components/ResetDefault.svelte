<script lang="ts">
  import { sameValue, showValue } from "$lib/sameValue";
  import type { DefaultValue } from "$lib/stores/defaults.svelte";

  // Small ↺ next to a setting's label, shown only where the value differs
  // from what a new project would get. A <span role=button>, not a
  // <button>: a button inside a <label> becomes the label's control, so a
  // click on the label text would reset the field.
  type Props = {
    current: unknown;
    def: DefaultValue | null;
    onreset: (value: unknown) => void;
    /** What the default looks like when its value is "not set". */
    emptyLabel?: string;
  };
  const { current, def, onreset, emptyLabel }: Props = $props();

  let differs = $derived(!!def && !sameValue(current, def.value));
  let shown = $derived(
    def && def.value === undefined && emptyLabel ? emptyLabel : showValue(def?.value),
  );

  function reset(e: Event) {
    e.preventDefault();
    e.stopPropagation();
    // def comes from $state: arrays are proxies, which structuredClone rejects.
    if (def) onreset($state.snapshot(def.value));
  }
</script>

{#if differs}
  <span
    role="button"
    tabindex="0"
    title="Reset to {def!.source} default: {shown}"
    aria-label="Reset to {def!.source} default"
    class="reset-default normal-case tracking-normal text-[11px] leading-none text-amber-400/80 hover:text-amber-300 cursor-pointer select-none"
    onclick={reset}
    onkeydown={(e) => { if (e.key === "Enter" || e.key === " ") reset(e); }}
  >↺</span>
{/if}
