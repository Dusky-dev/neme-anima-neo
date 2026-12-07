<script lang="ts">
  import { onMount } from "svelte";
  import * as api from "$lib/api";
  import { ApiError } from "$lib/api";
  import type { GlobalSettings, GlobalSettingsResponse } from "$lib/types";
  import { toasts } from "$lib/stores/toasts.svelte";
  import { THRESHOLD_SECTIONS } from "$lib/thresholdSections";
  import { defaultsStore } from "$lib/stores/defaults.svelte";
  import { unsaved } from "$lib/stores/unsaved.svelte";
  import { onDestroy } from "svelte";
  import { fieldLabel, groupTrainingKeys } from "$lib/trainingFieldGroups";
  import type { PresetName } from "$lib/types";

  const PRESET_NAMES: PresetName[] = ["style", "character"];

  // Defaults copied into every project created from now on. Every field is
  // optional: empty / "built-in" = not set, and the project gets the
  // built-in value shown as the placeholder. Existing projects never change.

  type Props = {
    /** Called after a save/reset with the new global thresholds, so the
     *  per-project page's Reset buttons use the fresh values. */
    onsaved?: (thresholds: GlobalSettings["thresholds"]) => void;
  };
  const { onsaved }: Props = $props();

  const PATH_FIELDS = [
    ["diffusion_pipe_dir", "diffusion-pipe folder"],
    ["dit_path", "Anima DiT (.safetensors)"],
    ["vae_path", "VAE (.safetensors)"],
    ["llm_path", "Text encoder (.safetensors)"],
  ] as const;

  const FLAG_FIELDS = [
    ["pause_before_tag", "Pause before tagging"],
    ["auto_delete_rejected", "Auto-delete rejected frames"],
    ["tag_autocomplete", "Tag autocomplete"],
  ] as const;

  let resp = $state<GlobalSettingsResponse | null>(null);
  let draft = $state<GlobalSettings>({ paths: {}, training: {}, presets: {}, thresholds: {}, project: {} });
  let saving = $state(false);
  let errors = $state<string[]>([]);

  function adopt(r: GlobalSettingsResponse) {
    resp = r;
    draft = structuredClone(r.settings);
    if (!draft.project.llm) draft.project.llm = {};
    // Rebuilt only here (load / save / reset), never reactively — a
    // reactive rebuild would wipe half-typed text whenever a select changes.
    const tt: Record<string, string> = {};
    for (const k of Object.keys(r.builtin.training)) tt[k] = fmt(r.settings.training[k]);
    trainingText = tt;
    const pt: Record<string, string> = {};
    for (const name of PRESET_NAMES) {
      for (const k of Object.keys(r.builtin.presets[name])) {
        pt[`${name}.${k}`] = fmt(r.settings.presets[name]?.[k]);
      }
    }
    presetText = pt;
    const th: Record<string, string> = {};
    for (const s of THRESHOLD_SECTIONS) {
      for (const f of s.fields) th[`${s.key}.${f.name}`] = fmt(r.settings.thresholds[s.key]?.[f.name]);
    }
    th["tag.exclude_tags"] = fmt(r.settings.thresholds.tag?.exclude_tags);
    thresholdText = th;
    defaultsStore.set(r);
    baseline = payloadKey();
  }

  // "Unsaved" = the payload a save would send differs from the loaded one.
  // A half-typed, unparseable number counts as unsaved.
  let baseline = $state("");
  function payloadKey(): string {
    try { return JSON.stringify(buildPayload()); } catch { return "invalid"; }
  }
  let dirty = $derived(!!resp && payloadKey() !== baseline);
  onDestroy(unsaved.register({
    label: "global defaults",
    dirty: () => dirty,
    save: async () => { await save(); return errors.length === 0; },
    discard: () => { if (resp) adopt($state.snapshot(resp) as GlobalSettingsResponse); },
  }));

  onMount(async () => {
    adopt(await api.getGlobalSettings());
  });

  // ---- generic field helpers --------------------------------------------

  function fmt(v: unknown): string {
    if (v === undefined || v === null) return "";
    if (Array.isArray(v)) return v.join(", ");
    return String(v);
  }

  /** Text → typed value, shaped after the built-in value's type. Returns
   *  undefined for "not set". Throws on unparseable numbers. */
  function parse(raw: string, builtin: unknown, key: string): unknown {
    const t = raw.trim();
    if (t === "") return undefined;
    if (typeof builtin === "number") {
      const n = Number(t);
      if (!Number.isFinite(n)) throw new Error(`${key}: "${t}" is not a number`);
      return n;
    }
    if (Array.isArray(builtin)) {
      const parts = t.split(",").map((x) => x.trim()).filter(Boolean);
      const numeric = builtin.length > 0 && typeof builtin[0] === "number";
      if (!numeric) return parts;
      return parts.map((x) => {
        const n = Number(x);
        if (!Number.isFinite(n)) throw new Error(`${key}: "${x}" is not a number`);
        return n;
      });
    }
    return t;
  }

  function setIn(obj: Record<string, unknown>, key: string, value: unknown) {
    if (value === undefined) delete obj[key];
    else obj[key] = value;
  }

  // Raw text buffers so a half-typed "0." doesn't get eaten by parsing.
  let trainingText = $state<Record<string, string>>({});
  /** ``"<preset>.<key>"`` → raw text. */
  let presetText = $state<Record<string, string>>({});
  let thresholdText = $state<Record<string, string>>({});
  /** Fields of TrainingConfig shown as text/number inputs, grouped by type. */
  let trainingKeys = $derived(resp ? Object.keys(resp.builtin.training) : []);
  let trainingGroups = $derived(groupTrainingKeys(trainingKeys));
  let trainingSetCount = $derived(
    trainingKeys.filter((k) =>
      typeof resp!.builtin.training[k] === "boolean" || k === "sample_prompts"
        ? draft.training[k] !== undefined
        : (trainingText[k] ?? "").trim() !== "",
    ).length,
  );
  let presetSetCount = $derived(
    Object.values(presetText).filter((v) => v.trim() !== "").length,
  );
  let thresholdSetCount = $derived(
    Object.values(draft.thresholds).reduce((a, s) => a + Object.keys(s).length, 0),
  );

  function triValue(v: boolean | undefined): string {
    return v === undefined ? "" : v ? "on" : "off";
  }
  function fromTri(raw: string): boolean | undefined {
    return raw === "" ? undefined : raw === "on";
  }

  function buildPayload(): GlobalSettings {
    const out: GlobalSettings = structuredClone($state.snapshot(draft)) as GlobalSettings;
    out.training = {};
    for (const k of trainingKeys) {
      if (typeof resp!.builtin.training[k] === "boolean") {
        if (draft.training[k] !== undefined) out.training[k] = draft.training[k];
        continue;
      }
      if (k === "sample_prompts") {
        if (draft.training[k] !== undefined) out.training[k] = draft.training[k];
        continue;
      }
      setIn(out.training, k, parse(trainingText[k] ?? "", resp!.builtin.training[k], k));
    }
    const presets: GlobalSettings["presets"] = {};
    for (const name of PRESET_NAMES) {
      for (const [k, builtin] of Object.entries(resp!.builtin.presets[name])) {
        let v = parse(presetText[`${name}.${k}`] ?? "", builtin, `${name} ${k}`);
        // Integer fields must stay integers (the server is strict).
        if (typeof v === "number" && Number.isInteger(builtin) && !Number.isInteger(v)) {
          throw new Error(`${name} ${k}: "${v}" must be a whole number`);
        }
        if (v !== undefined) (presets[name] ??= {})[k] = v;
      }
    }
    out.presets = presets;
    const th: GlobalSettings["thresholds"] = {};
    for (const s of THRESHOLD_SECTIONS) {
      for (const f of s.fields) {
        const key = `${s.key}.${f.name}`;
        const builtin = resp!.builtin.thresholds[s.key]?.[f.name];
        let v: unknown;
        if (f.type === "boolean") v = draft.thresholds[s.key]?.[f.name];
        else v = parse(thresholdText[key] ?? "", builtin, key);
        if (v !== undefined) (th[s.key] ??= {})[f.name] = v;
      }
    }
    const ex = parse(thresholdText["tag.exclude_tags"] ?? "", [], "exclude_tags");
    if (ex !== undefined && (ex as string[]).length) (th.tag ??= {}).exclude_tags = ex;
    out.thresholds = th;
    for (const [k] of PATH_FIELDS) {
      const v = (out.paths[k] ?? "").trim();
      if (v) out.paths[k] = v;
      else delete out.paths[k];
    }
    const llm = out.project.llm ?? {};
    for (const k of ["endpoint", "model", "prompt"] as const) {
      if (!(llm[k] ?? "").trim()) delete llm[k];
    }
    if (Object.keys(llm).length) out.project.llm = llm;
    else delete out.project.llm;
    return out;
  }

  function describeError(e: unknown): string[] {
    if (e instanceof ApiError && e.status === 422) {
      const d = (e.detail as { detail?: unknown })?.detail;
      if (Array.isArray(d)) {
        return d.map((x) =>
          typeof x === "string" ? x
          : `${(x as { loc?: unknown[] }).loc?.join(".") ?? ""}: ${(x as { msg?: string }).msg ?? ""}`,
        );
      }
    }
    return [e instanceof Error ? e.message : String(e)];
  }

  async function save() {
    errors = [];
    let payload: GlobalSettings;
    try {
      payload = buildPayload();
    } catch (e) {
      errors = [String((e as Error).message)];
      return;
    }
    saving = true;
    try {
      const r = await api.putGlobalSettings(payload);
      adopt(r);
      onsaved?.(r.settings.thresholds);
      toasts.success("Global defaults saved — new projects will use them.");
    } catch (e) {
      errors = describeError(e);
    } finally {
      saving = false;
    }
  }

  async function resetAll() {
    if (!confirm(
      "Reset every global default to the built-in value? Trainer paths are kept. "
      + "Existing projects are not changed.",
    )) return;
    const r = await api.resetGlobalSettings();
    adopt(r);
    onsaved?.(r.settings.thresholds);
    toasts.info("Global defaults reset to built-in.");
  }

  const inputCls =
    "w-full mt-1 px-3 py-1.5 bg-ink-950 border border-ink-700 rounded text-sm font-mono text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-accent-500";
  const labelCls = "block text-[10px] uppercase tracking-wide text-slate-500";
</script>

{#if !resp}
  <p class="text-slate-500 text-sm py-8 text-center">Loading…</p>
{:else}
  <div class="flex items-center justify-between mb-2">
    <h2 class="text-base font-semibold text-slate-200">Global defaults</h2>
    <div class="flex gap-2 items-center">
      <button type="button" onclick={resetAll} class="text-xs text-slate-500 hover:text-slate-300">
        Reset to built-in
      </button>
      {#if dirty}<span class="text-xs text-amber-400">unapplied changes</span>{/if}
      <button
        type="button" onclick={() => resp && adopt($state.snapshot(resp) as GlobalSettingsResponse)} disabled={!dirty || saving}
        class="px-3 py-1.5 text-xs rounded bg-ink-800 hover:bg-ink-700 text-slate-300 border border-ink-700 btn-disabled"
      >Discard</button>
      <button
        type="button" onclick={save} disabled={saving || (!dirty && !resp.file_problem)}
        class="px-4 py-1.5 text-xs rounded gradient-accent text-white btn-disabled"
      >{saving ? "Saving…" : "Apply"}</button>
    </div>
  </div>
  <p class="text-xs text-slate-500 mb-4">
    Copied into every project created from now on. Existing projects keep their
    own values. Leave a field empty (or on “built-in”) to use the value shown
    in grey. Stored in <code class="text-slate-400">{resp.path}</code>.
  </p>

  {#if resp.file_problem}
    <div class="mb-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
      {resp.file_problem}. Saving here moves the old file aside to
      <code>training-defaults.json.bad</code>.
    </div>
  {/if}

  {#if errors.length}
    <div class="mb-3 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-200">
      <p class="mb-1">Not saved:</p>
      <ul class="pl-4">{#each errors as err}<li class="list-disc">{err}</li>{/each}</ul>
    </div>
  {/if}

  <div class="bg-ink-900 border border-ink-700 rounded-xl p-4 mb-3">
    <h3 class="text-sm font-medium text-slate-200 mb-3">Workflow</h3>
    <div class="grid grid-cols-3 gap-3">
      {#each FLAG_FIELDS as [key, label] (key)}
        <label class="block">
          <span class={labelCls}>{label}</span>
          <select
            value={triValue(draft.project[key])}
            onchange={(e) => {
              const v = fromTri((e.target as HTMLSelectElement).value);
              if (v === undefined) delete draft.project[key];
              else draft.project[key] = v;
            }}
            class={inputCls}
          >
            <option value="">built-in ({resp.builtin.project[key] ? "on" : "off"})</option>
            <option value="on">on</option>
            <option value="off">off</option>
          </select>
        </label>
      {/each}
    </div>
  </div>

  <div class="bg-ink-900 border border-ink-700 rounded-xl p-4 mb-3">
    <h3 class="text-sm font-medium text-slate-200 mb-1">LLM captions</h3>
    <p class="text-xs text-slate-500 mb-3">The API key is never copied into new projects; set it per project.</p>
    <div class="grid grid-cols-2 gap-3">
      {#each [["enabled", "Enabled"], ["disable_thinking", "Disable thinking"]] as [key, label] (key)}
        <label class="block">
          <span class={labelCls}>{label}</span>
          <select
            value={triValue(draft.project.llm?.[key as "enabled"])}
            onchange={(e) => {
              const v = fromTri((e.target as HTMLSelectElement).value);
              const llm = (draft.project.llm ??= {}) as Record<string, unknown>;
              if (v === undefined) delete llm[key];
              else llm[key] = v;
            }}
            class={inputCls}
          >
            <option value="">built-in ({resp.builtin.project.llm[key] ? "on" : "off"})</option>
            <option value="on">on</option>
            <option value="off">off</option>
          </select>
        </label>
      {/each}
      {#each [["endpoint", "Endpoint"], ["model", "Model"]] as [key, label] (key)}
        <label class="block">
          <span class={labelCls}>{label}</span>
          <input
            value={fmt(draft.project.llm?.[key as "model"])}
            oninput={(e) => ((draft.project.llm ??= {})[key as "model"] = (e.target as HTMLInputElement).value)}
            placeholder={fmt(resp.builtin.project.llm[key]) || "not set"}
            class={inputCls}
          />
        </label>
      {/each}
    </div>
    <label class="block mt-3">
      <span class={labelCls}>Prompt</span>
      <textarea
        rows="3"
        value={fmt(draft.project.llm?.prompt)}
        oninput={(e) => ((draft.project.llm ??= {}).prompt = (e.target as HTMLTextAreaElement).value)}
        placeholder="built-in caption prompt"
        class={inputCls}
      ></textarea>
    </label>
  </div>

  <div class="bg-ink-900 border border-ink-700 rounded-xl p-4 mb-3">
    <h3 class="text-sm font-medium text-slate-200 mb-3">Trainer paths</h3>
    <div class="grid grid-cols-2 gap-3">
      {#each PATH_FIELDS as [key, label] (key)}
        <label class="block">
          <span class={labelCls}>{label}</span>
          <input
            value={draft.paths[key] ?? ""}
            oninput={(e) => (draft.paths[key] = (e.target as HTMLInputElement).value)}
            placeholder="not set"
            class={inputCls}
          />
        </label>
      {/each}
    </div>
  </div>

  <div class="bg-ink-900 border border-ink-700 rounded-xl p-4 mb-3">
    <h3 class="text-sm font-medium text-slate-200 mb-1">Training presets ({presetSetCount} set)</h3>
    <p class="text-xs text-slate-500 mb-3">
      What the style and character buttons in Training → Settings apply. Each
      preset keeps its own values, so changing one leaves the other alone. New
      projects start on style.
    </p>
    <div class="grid grid-cols-2 gap-4">
      {#each PRESET_NAMES as name (name)}
        <div class="rounded-lg border border-ink-700 bg-ink-950/40 p-3">
          <h4 class="text-xs font-medium text-slate-300 mb-2 capitalize">{name}</h4>
          <div class="grid grid-cols-1 gap-2">
            {#each Object.keys(resp.builtin.presets[name]) as key (key)}
              <label class="block">
                <span class={labelCls}>{fieldLabel(key)}</span>
                <input
                  value={presetText[`${name}.${key}`] ?? ""}
                  oninput={(e) => (presetText[`${name}.${key}`] = (e.target as HTMLInputElement).value)}
                  placeholder={fmt(resp.builtin.presets[name][key])}
                  class={inputCls}
                />
              </label>
            {/each}
          </div>
        </div>
      {/each}
    </div>
  </div>

  <details class="bg-ink-900 border border-ink-700 rounded-xl p-4 mb-3" open={trainingSetCount > 0}>
    <summary class="text-sm font-medium text-slate-200 cursor-pointer">
      Training ({trainingSetCount} set)
    </summary>
    <p class="text-xs text-slate-500 mt-2">
      Grouped like Training → Settings. Lists are comma-separated. The trigger
      token is per character and can't be a default.
    </p>
    {#each trainingGroups as group (group.title)}
      <h4 class="text-xs font-medium text-slate-300 mt-4 mb-2">{group.title}</h4>
      <div class="grid grid-cols-3 gap-3">
        {#each group.keys as key (key)}
          {#if key === "sample_prompts"}
            <label class="block col-span-3">
              <span class={labelCls}>sample prompts (one per line)</span>
              <textarea
                rows="3"
                value={((draft.training.sample_prompts as string[] | undefined) ?? []).join("\n")}
                oninput={(e) => {
                  const lines = (e.target as HTMLTextAreaElement).value.split("\n").map((l) => l.trim()).filter(Boolean);
                  if (lines.length) draft.training.sample_prompts = lines;
                  else delete draft.training.sample_prompts;
                }}
                placeholder="none"
                class={inputCls}
              ></textarea>
            </label>
          {:else if typeof resp.builtin.training[key] === "boolean"}
            <label class="block">
              <span class={labelCls}>{fieldLabel(key)}</span>
              <select
                value={triValue(draft.training[key] as boolean | undefined)}
                onchange={(e) => {
                  const v = fromTri((e.target as HTMLSelectElement).value);
                  if (v === undefined) delete draft.training[key];
                  else draft.training[key] = v;
                }}
                class={inputCls}
              >
                <option value="">built-in ({resp.builtin.training[key] ? "on" : "off"})</option>
                <option value="on">on</option>
                <option value="off">off</option>
              </select>
            </label>
          {:else}
            <label class="block" class:col-span-3={key === "launcher_override" || key === "sample_negative_prompt"}>
              <span class={labelCls}>{fieldLabel(key)}</span>
              {#if resp.choices[key]}
                <select
                  value={trainingText[key] ?? ""}
                  onchange={(e) => (trainingText[key] = (e.target as HTMLSelectElement).value)}
                  class={inputCls}
                >
                  <option value="">built-in ({fmt(resp.builtin.training[key])})</option>
                  {#each resp.choices[key] as opt (opt)}<option value={opt}>{opt}</option>{/each}
                </select>
              {:else}
                <input
                  value={trainingText[key] ?? ""}
                  oninput={(e) => (trainingText[key] = (e.target as HTMLInputElement).value)}
                  placeholder={fmt(resp.builtin.training[key]) || "empty"}
                  class={inputCls}
                />
              {/if}
            </label>
          {/if}
        {/each}
      </div>
    {/each}
  </details>

  <details class="bg-ink-900 border border-ink-700 rounded-xl p-4 mb-3" open={thresholdSetCount > 0}>
    <summary class="text-sm font-medium text-slate-200 cursor-pointer">
      Detection &amp; extraction thresholds ({thresholdSetCount} set)
    </summary>
    {#each THRESHOLD_SECTIONS as section (section.key)}
      <h4 class="text-xs text-slate-400 mt-4 mb-2">{section.label}</h4>
      <div class="grid grid-cols-3 gap-3">
        {#each section.fields as f (f.name)}
          <label class="block" title={f.help}>
            <span class={labelCls}>{f.name}</span>
            {#if f.type === "boolean"}
              <select
                value={triValue(draft.thresholds[section.key]?.[f.name] as boolean | undefined)}
                onchange={(e) => {
                  const v = fromTri((e.target as HTMLSelectElement).value);
                  const sec = (draft.thresholds[section.key] ??= {});
                  if (v === undefined) delete sec[f.name];
                  else sec[f.name] = v;
                }}
                class={inputCls}
              >
                <option value="">built-in ({f.placeholder})</option>
                <option value="on">on</option>
                <option value="off">off</option>
              </select>
            {:else}
              <input
                value={thresholdText[`${section.key}.${f.name}`] ?? ""}
                oninput={(e) => (thresholdText[`${section.key}.${f.name}`] = (e.target as HTMLInputElement).value)}
                placeholder={f.placeholder}
                class={inputCls}
              />
            {/if}
          </label>
        {/each}
        {#if section.key === "tag"}
          <label class="block col-span-3">
            <span class={labelCls}>exclude_tags (comma-separated)</span>
            <input
              value={thresholdText["tag.exclude_tags"] ?? ""}
              oninput={(e) => (thresholdText["tag.exclude_tags"] = (e.target as HTMLInputElement).value)}
              placeholder="none"
              class={inputCls}
            />
          </label>
        {/if}
      </div>
    {/each}
  </details>
{/if}
