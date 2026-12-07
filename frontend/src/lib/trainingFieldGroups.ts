// How the global defaults page groups the training fields: the same headings
// as Training → Settings, so a default is found where its project setting is.
// The style/character preset keys (learning rate, grad-accum, epochs) are not
// here — they have their own per-preset card.

export type TrainingFieldGroup = { title: string; keys: string[] };

export const TRAINING_FIELD_GROUPS: TrainingFieldGroup[] = [
  {
    title: "Adapter & optimizer",
    keys: [
      "rank", "alpha", "weight_decay", "eps", "warmup_steps", "gradient_clipping",
      "optimizer_betas",
    ],
  },
  {
    title: "Batching & resolution",
    keys: ["micro_batch_size", "resolutions", "enable_ar_bucket", "min_ar", "max_ar", "num_ar_buckets"],
  },
  {
    title: "Schedule & Anima specifics",
    keys: ["eval_every_n_epochs", "save_every_n_epochs", "sigmoid_scale", "llm_adapter_lr"],
  },
  { title: "Captioning", keys: ["caption_mode", "tag_dropout_pct"] },
  { title: "Checkpoint retention", keys: ["keep_last_n_checkpoints", "checkpoint_every_n_minutes"] },
  {
    title: "Samples",
    keys: [
      "sample_prompts", "sample_negative_prompt", "sample_every_n_epochs", "sample_defer_to_end",
      "sample_steps", "sample_sampler", "sample_scheduler", "sample_cfg", "sample_width",
      "sample_height", "sample_seed",
    ],
  },
  {
    title: "VRAM (set by “Fit in 8 GB”)",
    keys: ["transformer_dtype", "blocks_to_swap", "optimizer_type", "activation_checkpointing_mode"],
  },
  { title: "Launcher", keys: ["launcher_override"] },
];

/** ``TRAINING_FIELD_GROUPS`` limited to the keys the server offers, plus an
 *  "Other" group for any offered key no group names (a field added to the
 *  backend still shows up). Empty groups are dropped. */
export function groupTrainingKeys(available: string[]): TrainingFieldGroup[] {
  const have = new Set(available);
  const placed = new Set<string>();
  const out: TrainingFieldGroup[] = [];
  for (const g of TRAINING_FIELD_GROUPS) {
    const keys = g.keys.filter((k) => have.has(k));
    keys.forEach((k) => placed.add(k));
    if (keys.length) out.push({ title: g.title, keys });
  }
  const rest = available.filter((k) => !placed.has(k));
  if (rest.length) out.push({ title: "Other", keys: rest });
  return out;
}

/** Field name → label: ``sample_cfg`` → ``sample cfg``. */
export const fieldLabel = (key: string) => key.replace(/_/g, " ");
