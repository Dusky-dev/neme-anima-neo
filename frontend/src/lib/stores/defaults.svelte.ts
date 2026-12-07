import * as api from "$lib/api";
import type { GlobalSettingsResponse, PresetName } from "$lib/types";

type PathKey = "diffusion_pipe_dir" | "dit_path" | "vae_path" | "llm_path";

/** What a setting resets to: the user's global default where one is set,
 *  else the built-in value — the same thing a new project would get. */
export type DefaultValue = { value: unknown; source: "global" | "built-in" };

class DefaultsStore {
  resp = $state<GlobalSettingsResponse | null>(null);
  private loading: Promise<void> | null = null;

  /** Loads once; later calls reuse the result. */
  ensure(): Promise<void> {
    if (this.resp) return Promise.resolve();
    this.loading ??= api.getGlobalSettings()
      .then((r) => { this.resp = r; })
      .catch(() => { /* no reset icons without defaults */ })
      .finally(() => { this.loading = null; });
    return this.loading;
  }

  set(r: GlobalSettingsResponse) {
    this.resp = r;
  }

  private pick(global: unknown, builtin: unknown, hasBuiltin: boolean): DefaultValue | null {
    if (global !== undefined) return { value: global, source: "global" };
    if (hasBuiltin) return { value: builtin, source: "built-in" };
    return null;
  }

  /** ``preset`` is the project's current preset: the keys a preset owns
   *  (learning rate, grad-accum, epochs) reset to that preset's default. */
  training(key: string, preset?: string): DefaultValue | null {
    const r = this.resp;
    if (!r) return null;
    if (key in r.settings.paths) {
      return { value: r.settings.paths[key as PathKey], source: "global" };
    }
    const presets = r.builtin.presets ?? {};
    const name = (preset && preset in presets ? preset : "style") as PresetName;
    if (presets[name] && key in presets[name]) {
      return this.pick(r.settings.presets?.[name]?.[key], presets[name][key], true);
    }
    return this.pick(r.settings.training[key], r.builtin.training[key], key in r.builtin.training);
  }

  /** What applying a preset sets: its built-in values with the user's
   *  global defaults for that preset on top. Null until loaded. */
  presetValues(name: string): Record<string, unknown> | null {
    const r = this.resp;
    if (!r?.builtin.presets || !(name in r.builtin.presets)) return null;
    const n = name as PresetName;
    return { ...r.builtin.presets[n], ...(r.settings.presets?.[n] ?? {}) };
  }

  /** Thresholds are stored as overrides: "built-in" means no override
   *  (value undefined), since the project then uses the code default. */
  threshold(section: string, field: string): DefaultValue | null {
    const r = this.resp;
    if (!r) return null;
    const g = r.settings.thresholds[section]?.[field];
    return g !== undefined ? { value: g, source: "global" } : { value: undefined, source: "built-in" };
  }

  thresholdBuiltin(section: string, field: string): unknown {
    return this.resp?.builtin.thresholds[section]?.[field];
  }

  project(key: "pause_before_tag" | "auto_delete_rejected" | "tag_autocomplete"): DefaultValue | null {
    const r = this.resp;
    if (!r) return null;
    return this.pick(r.settings.project[key], r.builtin.project[key], key in r.builtin.project);
  }

  llm(key: "enabled" | "endpoint" | "model" | "prompt" | "disable_thinking"): DefaultValue | null {
    const r = this.resp;
    if (!r) return null;
    return this.pick(r.settings.project.llm?.[key], r.builtin.project.llm[key], key in r.builtin.project.llm);
  }
}

export const defaultsStore = new DefaultsStore();
