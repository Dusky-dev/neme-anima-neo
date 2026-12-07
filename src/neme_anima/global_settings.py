"""Global defaults applied to every NEW project.

Stored in ``<state dir>/training-defaults.json`` — the file the installer
already writes with the trainer paths — so there is one defaults mechanism,
not two. ``<state dir>`` is resolved by :func:`neme_anima.locations.state_dir`
(``$NEME_STATE_DIR``, else ``<repo>/.neme-anima``), the same rule the server
and the tag-list download use.

File shape (every section optional; a section holds only the keys the user
set, so "not set" always means "use the built-in default")::

    {
      "diffusion_pipe_dir": "...", "dit_path": "...",     # installer paths,
      "vae_path": "...", "llm_path": "...",               # top level (legacy)
      "training":   {"rank": 16, ...},                    # TrainingConfig
      "presets":    {"style": {"epochs": 30},             # per-preset values
                     "character": {"learning_rate": 6e-5}},
      "thresholds": {"detect": {"frame_stride": 2}, ...}, # Thresholds overrides
      "project":    {"pause_before_tag": false,
                     "llm": {"endpoint": "...", "model": "..."}}
    }

The style/character presets own :data:`PRESET_KEYS`: each preset has its
own built-in values (:data:`BUILTIN_PRESETS`) and its own global defaults,
so changing the character preset's epochs leaves style's alone. Those keys
are never a flat ``training`` default; an older file that has one there is
read as that value for both presets.

Precedence: built-in < global default < per-project value. Defaults are
copied into a project when it is created (:func:`apply_to_new_project`);
changing them later never touches existing projects. The one historical
exception is kept as-is: ``TrainingConfig.__post_init__`` fills *empty* trainer
paths from this file whenever a config is built, so a project created before
the installer ran still picks up the paths.

Reading is lenient — a hand-edited file with a wrong type or unknown key
must never break project creation, so bad entries are dropped. Writing
(the API's PUT) is strict and validated by the server layer.
"""

from __future__ import annotations

import copy
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

PATH_KEYS: tuple[str, ...] = ("diffusion_pipe_dir", "dit_path", "vae_path", "llm_path")

# Training fields that must never become a global default: they identify one
# character's LoRA, not a preference. Paths live at the top level instead.
# ``preset`` is only a label for the bundle of values the Training tab last
# applied; seeding the label without the values would mislabel new projects.
TRAINING_DENY: frozenset[str] = frozenset({"trigger_token", "preset", *PATH_KEYS})

# Free-text fields that only take a known set of values. The backend
# doesn't validate these at run time (a typo just silently changes
# behaviour), so a global default — copied into every new project — must
# be one of them.
TRAINING_CHOICES: dict[str, tuple[str, ...]] = {
    "caption_mode": ("tags", "nl", "mixed"),
    "transformer_dtype": ("bfloat16",),  # fp8 is refused by validate_for_run
    "optimizer_type": ("adamw_optimi", "AdamW8bitKahan"),
    "activation_checkpointing_mode": ("default", "unsloth"),
    "sample_sampler": (
        "euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral", "lms",
        "dpmpp_2s_ancestral", "dpmpp_2m", "ddim", "uni_pc", "res_multistep",
    ),
    "sample_scheduler": (
        "simple", "normal", "karras", "exponential", "sgm_uniform", "beta",
        "ddim_uniform",
    ),
}


# The training values a style/character preset sets. They're defaulted per
# preset (``presets`` section), never in the flat ``training`` section.
PRESET_KEYS: tuple[str, ...] = ("learning_rate", "gradient_accumulation_steps", "epochs")
PRESET_NAMES: tuple[str, ...] = ("style", "character")
# style = the reference recipe (and TrainingConfig's own defaults); character
# raises lr — community reports say 2e-5 is too low for character identity.
BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "style": {"learning_rate": 2e-5, "gradient_accumulation_steps": 4, "epochs": 40},
    "character": {"learning_rate": 5e-5, "gradient_accumulation_steps": 2, "epochs": 60},
}


def training_value_ok(key: str, value: Any) -> bool:
    choices = TRAINING_CHOICES.get(key)
    return choices is None or value in choices

# The thresholds a global default may set — exactly what the per-project
# Settings page exposes (frontend/src/lib/thresholdSections.ts), so nothing
# can be seeded into a project that the user can't see or edit there.
THRESHOLD_FIELDS: dict[str, tuple[str, ...]] = {
    "scene": ("threshold", "min_scene_len_frames"),
    "detect": ("person_score_min", "frame_stride", "detect_faces"),
    "track": ("track_thresh", "match_thresh", "min_tracklet_len"),
    "identify": (
        "body_max_distance_strict", "body_max_distance_loose",
        "sample_frames_per_tracklet",
    ),
    "frame_select": ("candidate_cap", "dedup_min_frame_gap", "top_k_short", "top_k_long"),
    "crop": ("longest_side", "pad_ratio"),
    "tag": ("general_threshold", "character_threshold", "exclude_tags"),
    "dedup": ("distance_threshold", "lookback_frames", "move_to_rejected", "cross_video"),
}

PROJECT_FLAGS: tuple[str, ...] = ("pause_before_tag", "auto_delete_rejected", "tag_autocomplete")
# ``api_key`` is deliberately absent: a secret shouldn't be copied into
# every new project's project.json behind the user's back.
LLM_FIELDS: tuple[str, ...] = ("enabled", "endpoint", "model", "prompt", "disable_thinking")

SECTIONS: tuple[str, ...] = ("training", "presets", "thresholds", "project")


def state_dir() -> Path:
    from neme_anima.locations import state_dir as _state_dir

    return _state_dir()


def settings_path() -> Path:
    return state_dir() / "training-defaults.json"


# ----------------------------------------------------------------- built-ins


def builtin_defaults() -> dict[str, Any]:
    """The values a project gets when no global default is set."""
    from neme_anima.config import Thresholds
    from neme_anima.storage.project import LLMConfig, Project, TrainingConfig

    t = Thresholds()
    training: dict[str, Any] = {}
    for f in fields(TrainingConfig):
        if f.name in TRAINING_DENY or f.name in PRESET_KEYS:
            continue
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        training[f.name] = copy.deepcopy(default)
    llm = LLMConfig()
    proj_defaults = {f.name: f.default for f in fields(Project) if f.name in PROJECT_FLAGS}
    return {
        "training": training,
        "presets": copy.deepcopy(BUILTIN_PRESETS),
        "thresholds": {
            section: {
                name: _jsonable(getattr(getattr(t, section), name)) for name in names
            }
            for section, names in THRESHOLD_FIELDS.items()
        },
        "project": {
            **proj_defaults,
            "llm": {name: getattr(llm, name) for name in LLM_FIELDS},
        },
    }


def _jsonable(v: Any) -> Any:
    return list(v) if isinstance(v, tuple) else v


# ------------------------------------------------------------ type checking


def _same_kind(default: Any, value: Any) -> bool:
    """Type check used when READING the file: bool is not an int here, an
    int is fine where a float is expected, lists must hold the same kind as
    the default list (when it has any items)."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, (list, tuple)):
        if not isinstance(value, list):
            return False
        if default:
            return all(_same_kind(default[0], v) for v in value)
        return all(isinstance(v, str) for v in value)  # e.g. exclude_tags, prompts
    return False


def _coerce(default: Any, value: Any) -> Any:
    if isinstance(default, float) and not isinstance(default, bool):
        return float(value)
    if isinstance(default, (list, tuple)):
        return list(value)
    return value


def sanitize(raw: dict | None) -> dict[str, Any]:
    """Drop everything that isn't a known key with the right kind of value.

    Returns ``{"paths": {...}, "training": {...}, "presets": {...},
    "thresholds": {...}, "project": {...}}`` with every section present
    (possibly empty). ``presets`` only holds presets with a key set.
    """
    raw = raw if isinstance(raw, dict) else {}
    builtin = builtin_defaults()
    out: dict[str, Any] = {
        "paths": {}, "training": {}, "presets": {}, "thresholds": {}, "project": {},
    }

    for key in PATH_KEYS:
        v = raw.get(key)
        if isinstance(v, str) and v:
            out["paths"][key] = v

    tr = raw.get("training")
    if isinstance(tr, dict):
        for k, v in tr.items():
            if (
                k in builtin["training"] and _same_kind(builtin["training"][k], v)
                and training_value_ok(k, v)
            ):
                out["training"][k] = _coerce(builtin["training"][k], v)

    presets = raw.get("presets")
    for name in PRESET_NAMES:
        values = presets.get(name) if isinstance(presets, dict) else None
        if not isinstance(values, dict):
            continue
        kept = {
            k: _coerce(BUILTIN_PRESETS[name][k], v)
            for k, v in values.items()
            if k in PRESET_KEYS and _same_kind(BUILTIN_PRESETS[name][k], v)
        }
        if kept:
            out["presets"][name] = kept
    # Legacy: a preset key in the flat section (written before presets had
    # their own defaults) counts for every preset that doesn't set it.
    if isinstance(tr, dict):
        for k in PRESET_KEYS:
            v = tr.get(k)
            if v is None or not _same_kind(BUILTIN_PRESETS["style"][k], v):
                continue
            for name in PRESET_NAMES:
                out["presets"].setdefault(name, {}).setdefault(
                    k, _coerce(BUILTIN_PRESETS[name][k], v),
                )

    th = raw.get("thresholds")
    if isinstance(th, dict):
        for section, values in th.items():
            if section not in THRESHOLD_FIELDS or not isinstance(values, dict):
                continue
            kept = {
                k: _coerce(builtin["thresholds"][section][k], v)
                for k, v in values.items()
                if k in THRESHOLD_FIELDS[section]
                and _same_kind(builtin["thresholds"][section][k], v)
            }
            if kept:
                out["thresholds"][section] = kept

    pr = raw.get("project")
    if isinstance(pr, dict):
        for k in PROJECT_FLAGS:
            if isinstance(pr.get(k), bool):
                out["project"][k] = pr[k]
        llm = pr.get("llm")
        if isinstance(llm, dict):
            kept_llm = {
                k: v for k, v in llm.items()
                if k in LLM_FIELDS and _same_kind(builtin["project"]["llm"][k], v)
            }
            if kept_llm:
                out["project"]["llm"] = kept_llm
    return out


# ------------------------------------------------------------- file access


def _parse_file() -> tuple[dict, str | None]:
    """``(data, problem)``. ``problem`` is set when the file exists but can't
    be used — the data is then ``{}`` so nothing downstream breaks."""
    path = settings_path()
    if not path.is_file():
        return {}, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        return {}, f"{path.name} is not valid JSON ({e}); its values are ignored"
    if not isinstance(data, dict):
        return {}, f"{path.name} is not a JSON object; its values are ignored"
    return data, None


def _read_raw() -> dict:
    return _parse_file()[0]


def file_problem() -> str | None:
    """Why the defaults file is being ignored, if it is."""
    return _parse_file()[1]


def _read_raw_for_write() -> tuple[dict, Path | None]:
    """Read before a write. A file that exists but doesn't parse is moved
    aside to ``<name>.bad`` first, so a hand edit with a typo is never
    silently overwritten. Returns the data and the backup path, if any."""
    data, problem = _parse_file()
    if problem is None:
        return data, None
    path = settings_path()
    backup = path.with_name(path.name + ".bad")
    path.replace(backup)
    return {}, backup


def load() -> dict[str, Any]:
    """Sanitized global settings (see :func:`sanitize`)."""
    return sanitize(_read_raw())


def _write_raw(data: dict) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(settings: dict[str, Any]) -> dict[str, Any]:
    """Replace the paths + sections with ``settings`` (already validated by
    the caller). Unknown top-level keys already in the file are preserved."""
    clean = sanitize({
        **(settings.get("paths") or {}),
        **{s: settings.get(s) for s in SECTIONS},
    })
    raw, _ = _read_raw_for_write()
    for key in PATH_KEYS:
        raw.pop(key, None)
    raw.update(clean["paths"])
    # ``clean`` already folded any legacy flat preset key into ``presets``.
    for section in SECTIONS:
        if clean[section]:
            raw[section] = clean[section]
        else:
            raw.pop(section, None)
    _write_raw(raw)
    return clean


def reset() -> dict[str, Any]:
    """Back to built-in defaults for new projects. The installer's trainer
    paths are kept — they describe the machine, not a preference."""
    raw, _ = _read_raw_for_write()
    for section in SECTIONS:
        raw.pop(section, None)
    _write_raw(raw)
    return sanitize(raw)


def set_paths(paths: dict[str, str]) -> Path | None:
    """Set trainer paths (installer entry point), leaving every other key of
    the file alone. Empty values are ignored. Returns the path a corrupt
    previous file was moved to, if that happened."""
    raw, backup = _read_raw_for_write()
    for key, value in paths.items():
        if key in PATH_KEYS and value:
            raw[key] = str(value)
    _write_raw(raw)
    return backup


# ----------------------------------------------------------- application


def preset_values(name: str, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """What applying preset ``name`` sets: its built-in values with the
    user's global defaults for that preset on top. ``{}`` for an unknown
    preset."""
    if name not in BUILTIN_PRESETS:
        return {}
    settings = settings if settings is not None else load()
    return {**BUILTIN_PRESETS[name], **(settings["presets"].get(name) or {})}


def apply_training(cfg: Any, settings: dict[str, Any] | None = None) -> None:
    """Flat training defaults, then the values of the config's preset."""
    settings = settings if settings is not None else load()
    for k, v in settings["training"].items():
        setattr(cfg, k, copy.deepcopy(v))
    for k, v in preset_values(cfg.preset, settings).items():
        setattr(cfg, k, v)


def apply_to_new_project(project: Any, settings: dict[str, Any] | None = None) -> None:
    """Seed a freshly created project from the global defaults. Copies
    values, so later edits to the global file never reach this project."""
    settings = settings if settings is not None else load()
    if project.characters:
        apply_training(project.characters[0].training, settings)
    if settings["thresholds"]:
        project.thresholds_overrides = copy.deepcopy(settings["thresholds"])
    for k in PROJECT_FLAGS:
        if k in settings["project"]:
            setattr(project, k, settings["project"][k])
    for k, v in (settings["project"].get("llm") or {}).items():
        setattr(project.llm, k, v)


__all__ = [
    "BUILTIN_PRESETS",
    "LLM_FIELDS",
    "PATH_KEYS",
    "PRESET_KEYS",
    "PRESET_NAMES",
    "PROJECT_FLAGS",
    "THRESHOLD_FIELDS",
    "TRAINING_CHOICES",
    "TRAINING_DENY",
    "apply_to_new_project",
    "apply_training",
    "builtin_defaults",
    "file_problem",
    "load",
    "preset_values",
    "reset",
    "sanitize",
    "save",
    "set_paths",
    "settings_path",
    "state_dir",
]
