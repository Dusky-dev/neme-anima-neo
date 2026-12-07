<script lang="ts">
  import ResetDefault from "./ResetDefault.svelte";
  import { defaultsStore } from "$lib/stores/defaults.svelte";
  import { trainingStore } from "$lib/stores/training.svelte";
  import type { TrainingConfig } from "$lib/types";

  type Props = { field: keyof TrainingConfig; onreset?: (value: unknown) => void };
  const { field, onreset }: Props = $props();
</script>

<ResetDefault
  current={trainingStore.config?.[field]}
  def={defaultsStore.training(field, trainingStore.config?.preset)}
  onreset={(v) => {
    trainingStore.stage({ [field]: v } as Partial<TrainingConfig>);
    onreset?.(v);
  }}
/>
