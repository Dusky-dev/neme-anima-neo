"""kohya-ss style ``ss_*`` metadata for LoRA safetensors.

LoRA browsers and UIs (A1111/Forge's LoRA cards, the additional-networks
extension, Civitai's uploader) read the ``ss_*`` keys that kohya-ss
sd-scripts writes, above all ``ss_tag_frequency``. diffusion-pipe writes
none of them, so neme-anima adds them when it tags a checkpoint.

Formats follow sd-scripts (``train_network.py`` and
``library/dataset.py::set_tag_frequency``, checked against the source):

* ``ss_tag_frequency`` = ``json.dumps({dir_name: {tag: count}})``, where
  ``dir_name`` is the basename of the image directory and each caption is
  split on ``,``, stripped and lower-cased. One count per caption that
  contains the tag (repeats are NOT multiplied in).
* ``ss_dataset_dirs`` = ``json.dumps({dir_name: {"n_repeats": int,
  "img_count": int}})``.
* ``ss_num_train_images`` = images × repeats, summed.
* Every value is a string (safetensors metadata is ``str -> str``).

Only keys that are true for a diffusion-pipe Anima LoRA are written: no
``ss_network_module`` (diffusion-pipe LoRAs aren't kohya ``networks.lora``),
no ``ss_network_alpha`` (the Anima recipe ignores alpha), no model hashes.
Hyperparameters come from the run's own ``run.toml`` / ``dataset.toml``,
never from the project's *current* settings, so a backfill on an old run
reports what that run actually used.

Tag counts come from (in order of preference):

1. ``<run>/tag_frequency.json`` — snapshot taken when the run started, i.e.
   exactly the captions the trainer read.
2. ``<run>/dataset/`` — the run's staged dataset as it is NOW. Old runs have
   no snapshot; their staged sidecars are symlinks to the project's kept
   ``.txt`` files, so they reflect any caption edits made since.
   If dataset.toml's absolute paths are dead (the project folder moved),
   its directories are looked up by name under ``<run>/dataset``.
3. The project's current kept frames, put through the same caption rewrite
   staging does (core-tag pruning, the owning character's trigger) and, for
   multi-character projects, split per character like the staged dataset.

The first time a fallback is used, its result is saved as the run's snapshot
(with its source), so a backfilled LoRA keeps the same counts on every later
export or tag-loras. ``neme_anima_tag_frequency_source`` records which one
was used.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neme_anima.tag import split_sidecar

if TYPE_CHECKING:
    from collections.abc import Callable

    from neme_anima.storage.project import Project

SNAPSHOT_NAME = "tag_frequency.json"
# Version 1 kept-frames backfills counted captions without the trigger and
# are recomputed once. Every other snapshot stays frozen.
SNAPSHOT_VERSION = 2
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

SOURCE_SNAPSHOT = "run-start snapshot"
SOURCE_STAGED = "staged dataset at tagging time (captions may have changed since the run)"
SOURCE_KEPT = "project kept frames at tagging time (captions may have changed since the run)"


def _images(directory: Path) -> list[Path]:
    """Trainable images in ``directory``; broken symlinks are skipped."""
    if not directory.is_dir():
        return []
    return [
        img for img in sorted(directory.iterdir())
        if img.suffix.lower() in _IMAGE_EXTS
        and not img.stem.endswith("_crop")
        and img.is_file()
    ]


def _count(
    images: list[Path], transform: Callable[[str, str], str] | None = None,
) -> tuple[int, dict[str, int]]:
    freq: Counter[str] = Counter()
    for img in images:
        txt = img.with_suffix(".txt")
        try:
            text = txt.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if transform is not None:
            text = transform(img.stem, text)
        tag_line, _description = split_sidecar(text)
        for tag in tag_line.split(","):
            tag = tag.strip()
            if tag:
                freq[tag.lower()] += 1
    return len(images), dict(freq)


def count_dir(directory: Path) -> tuple[int, dict[str, int]]:
    """``(img_count, tag_frequency)`` for one image directory, kohya-style.

    Images whose file (or symlink target) is gone are skipped. The tag line
    is the sidecar's first line — the second line is the optional LLM
    description, which isn't a tag list.
    """
    return _count(_images(directory))


def _load_toml(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _dataset_dirs(run_dir: Path) -> list[tuple[Path, float]]:
    """``[(dir, num_repeats)]`` from the run's dataset.toml. Paths are
    absolute; after a project folder move they no longer exist and the
    caller falls back (see :func:`tag_frequency_for_run`)."""
    data = _load_toml(run_dir / "dataset.toml")
    out: list[tuple[Path, int]] = []
    for block in data.get("directory", []) or []:
        raw = block.get("path")
        if not isinstance(raw, str):
            continue
        # Balancing multipliers are fractional (rounded to 0.1): keep the
        # number exactly as dataset.toml has it.
        repeats = block.get("num_repeats", 1)
        if isinstance(repeats, bool) or not isinstance(repeats, (int, float)):
            repeats = 1
        out.append((Path(raw), repeats))
    return out


def _dir_key(path: Path | str, used: set[str]) -> str:
    # kohya keys by the directory's basename and de-duplicates with " (2)".
    base = (path if isinstance(path, str) else path.name) or "dataset"
    key, i = base, 2
    while key in used:
        key = f"{base} ({i})"
        i += 1
    used.add(key)
    return key


def _relocate(run_dir: Path, path: Path) -> Path:
    """dataset.toml paths are absolute. After the project folder moved they
    are dead; the same directory is still under ``<run>/dataset``."""
    if path.is_dir():
        return path
    staged = run_dir / "dataset"
    return staged if path.name == "dataset" else staged / path.name


def _collect(dirs: list[tuple[Path, float]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    used: set[str] = set()
    for path, repeats in dirs:
        img_count, freq = count_dir(path)
        if img_count == 0:
            continue
        out[_dir_key(path, used)] = {
            "n_repeats": repeats, "img_count": img_count, "tags": freq,
        }
    return out


def snapshot_tag_frequency(run_dir: Path) -> Path | None:
    """Record the tag counts of the dataset this run is about to train on.

    Call right after the dataset is staged and dataset.toml is written.
    Atomic; returns the snapshot path, or None if nothing was found.
    """
    run_dir = Path(run_dir)
    dirs = _collect(_dataset_dirs(run_dir))
    if not dirs:
        return None
    return _write_snapshot(run_dir, dirs, SOURCE_SNAPSHOT)


def _collect_kept(
    run_dir: Path, kept_dir: Path, project: Project | None,
) -> dict[str, dict[str, Any]]:
    """Tag counts from the project's kept frames, as staging would rewrite
    and group them. Repeats come from the run's dataset.toml when it names
    the same group, else 1."""
    images = _images(Path(kept_dir))
    if not images:
        return {}
    if project is None:
        img_count, freq = _count(images)
        return {"kept": {"n_repeats": 1, "img_count": img_count, "tags": freq}}

    from neme_anima import training as training_lib

    transform = training_lib.staged_caption_transform(project)
    scope = training_lib.read_run_scope(run_dir)
    if scope is not None:
        # A one-character run trained only that character's frames.
        owners = training_lib.frame_owner_map(project)
        groups = {"kept": [img for img in images if owners.get(img.stem) == scope]}
        if not groups["kept"]:
            return {}
    elif len(project.characters) <= 1:
        groups = {"kept": images}
    else:
        # One trained directory per character: frames owned by no current
        # character are staged apart but never trained, so leave them out.
        owners = training_lib.frame_owner_map(project)
        known = {c.slug for c in project.characters}
        groups = {}
        for img in images:
            slug = owners.get(img.stem)
            if slug in known:
                groups.setdefault(slug, []).append(img)
    repeats_by_name = {p.name: r for p, r in _dataset_dirs(run_dir)}
    out: dict[str, dict[str, Any]] = {}
    used: set[str] = set()
    for name, group in sorted(groups.items()):
        img_count, freq = _count(group, transform)
        out[_dir_key(name, used)] = {
            "n_repeats": repeats_by_name.get(name, 1),
            "img_count": img_count, "tags": freq,
        }
    return out


def _write_snapshot(run_dir: Path, dirs: dict, source: str) -> Path:
    target = run_dir / SNAPSHOT_NAME
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps({
        "version": SNAPSHOT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "source": source,
        "dirs": dirs,
    }, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _read_snapshot(
    run_dir: Path, *, allow_stale: bool = False,
) -> tuple[dict[str, dict[str, Any]], str] | None:
    try:
        raw = json.loads((run_dir / SNAPSHOT_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    dirs = raw.get("dirs")
    if not isinstance(dirs, dict) or not dirs:
        return None
    source = str(raw.get("source") or SOURCE_SNAPSHOT)
    version = raw.get("version")
    if not allow_stale and source == SOURCE_KEPT and (
        not isinstance(version, int) or version < 2
    ):
        # A version-1 kept-frames backfill counted captions without the
        # trigger: redo it. Staged-dataset backfills already had it.
        return None
    return dirs, source


def tag_frequency_for_run(
    run_dir: Path, *, project: Project | None = None, kept_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """``(dirs, source)`` — see the module docstring for the fallback order.
    ``({}, None)`` when no captions can be found anywhere. Pass ``project``
    so the kept-frames fallback adds triggers and prunes core tags."""
    run_dir = Path(run_dir)
    if kept_dir is None and project is not None:
        kept_dir = project.kept_dir
    snap = _read_snapshot(run_dir)
    if snap:
        return snap
    found: tuple[dict, str] | None = None
    staged = _collect([
        (_relocate(run_dir, path), repeats) for path, repeats in _dataset_dirs(run_dir)
    ])
    if not staged and (run_dir / "dataset").is_dir():
        staged = _collect([(run_dir / "dataset", 1)])
    if staged:
        found = (staged, SOURCE_STAGED)
    elif kept_dir is not None:
        kept = _collect_kept(run_dir, Path(kept_dir), project)
        if kept:
            found = (kept, SOURCE_KEPT)
    if found is None:
        # A stale backfill we meant to redo is still better than nothing.
        return _read_snapshot(run_dir, allow_stale=True) or ({}, None)
    # Freeze the backfill: once a LoRA has been given these counts, later
    # caption edits (or a re-extract) must not quietly change them on the
    # next export or tag-loras. Best effort; a read-only run dir is fine.
    if run_dir.is_dir():
        try:
            _write_snapshot(run_dir, found[0], found[1])
        except OSError:
            pass
    return found


_EPOCH_RE = re.compile(r"^epoch(\d+)$")


def build_kohya_metadata(
    run_dir: Path, checkpoint_dir: Path, *,
    project: Project | None = None, kept_dir: Path | None = None,
) -> dict[str, str]:
    """All ``ss_*`` keys we can state truthfully for this checkpoint."""
    run_dir = Path(run_dir)
    checkpoint_dir = Path(checkpoint_dir)
    out: dict[str, str] = {}

    run = _load_toml(run_dir / "run.toml")
    dataset = _load_toml(run_dir / "dataset.toml")
    optimizer = run.get("optimizer") or {}
    adapter = run.get("adapter") or {}

    def put(key: str, value: Any) -> None:
        # sd-scripts stringifies with str() (``True``, ``2e-05``), not JSON.
        if value is not None and value != "":
            out[key] = str(value)

    put("ss_output_name", run_dir.name)
    put("ss_base_model_version", (run.get("model") or {}).get("type"))
    put("ss_network_dim", adapter.get("rank"))
    put("ss_learning_rate", optimizer.get("lr"))
    put("ss_optimizer", optimizer.get("type"))
    put("ss_num_epochs", run.get("epochs"))
    put("ss_gradient_accumulation_steps", run.get("gradient_accumulation_steps"))
    put("ss_lr_warmup_steps", run.get("warmup_steps"))
    put("ss_max_grad_norm", run.get("gradient_clipping"))
    put("ss_batch_size_per_device", run.get("micro_batch_size_per_gpu"))
    res = dataset.get("resolutions")
    if isinstance(res, list) and res:
        put("ss_resolution", (max(res), max(res)))  # largest bucket, kohya's tuple form
    if "enable_ar_bucket" in dataset:
        put("ss_enable_bucket", bool(dataset["enable_ar_bucket"]))
    m = _EPOCH_RE.match(checkpoint_dir.name)
    if m:
        put("ss_epoch", int(m.group(1)))

    dirs, source = tag_frequency_for_run(run_dir, project=project, kept_dir=kept_dir)
    if dirs:
        out["ss_tag_frequency"] = json.dumps({k: v["tags"] for k, v in dirs.items()})
        out["ss_dataset_dirs"] = json.dumps({
            k: {"n_repeats": v["n_repeats"], "img_count": v["img_count"]}
            for k, v in dirs.items()
        })
        out["ss_num_train_images"] = str(round(
            sum(v["img_count"] * v["n_repeats"] for v in dirs.values()),
        ))
        out["neme_anima_tag_frequency_source"] = source or ""
    return out


__all__ = [
    "SNAPSHOT_NAME",
    "build_kohya_metadata",
    "count_dir",
    "snapshot_tag_frequency",
    "tag_frequency_for_run",
]
