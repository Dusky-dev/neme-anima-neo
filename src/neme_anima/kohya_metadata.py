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
3. The project's current kept frames.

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
from typing import Any

from neme_anima.tag import split_sidecar

SNAPSHOT_NAME = "tag_frequency.json"
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

SOURCE_SNAPSHOT = "run-start snapshot"
SOURCE_STAGED = "staged dataset at tagging time (captions may have changed since the run)"
SOURCE_KEPT = "project kept frames at tagging time (captions may have changed since the run)"


def count_dir(directory: Path) -> tuple[int, dict[str, int]]:
    """``(img_count, tag_frequency)`` for one image directory, kohya-style.

    Images whose file (or symlink target) is gone are skipped. The tag line
    is the sidecar's first line — the second line is the optional LLM
    description, which isn't a tag list.
    """
    freq: Counter[str] = Counter()
    img_count = 0
    if not directory.is_dir():
        return 0, {}
    for img in sorted(directory.iterdir()):
        if img.suffix.lower() not in _IMAGE_EXTS or img.stem.endswith("_crop"):
            continue
        if not img.is_file():  # broken symlink
            continue
        img_count += 1
        txt = img.with_suffix(".txt")
        try:
            tag_line, _description = split_sidecar(txt.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        for tag in tag_line.split(","):
            tag = tag.strip()
            if tag:
                freq[tag.lower()] += 1
    return img_count, dict(freq)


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


def _dir_key(path: Path, used: set[str]) -> str:
    # kohya keys by the directory's basename and de-duplicates with " (2)".
    base = path.name or "dataset"
    key, i = base, 2
    while key in used:
        key = f"{base} ({i})"
        i += 1
    used.add(key)
    return key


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


def _write_snapshot(run_dir: Path, dirs: dict, source: str) -> Path:
    target = run_dir / SNAPSHOT_NAME
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps({
        "version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "source": source,
        "dirs": dirs,
    }, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _read_snapshot(run_dir: Path) -> tuple[dict[str, dict[str, Any]], str] | None:
    try:
        raw = json.loads((run_dir / SNAPSHOT_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    dirs = raw.get("dirs")
    if not isinstance(dirs, dict) or not dirs:
        return None
    return dirs, str(raw.get("source") or SOURCE_SNAPSHOT)


def tag_frequency_for_run(
    run_dir: Path, *, kept_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """``(dirs, source)`` — see the module docstring for the fallback order.
    ``({}, None)`` when no captions can be found anywhere."""
    run_dir = Path(run_dir)
    snap = _read_snapshot(run_dir)
    if snap:
        return snap
    found: tuple[dict, str] | None = None
    staged = _collect(_dataset_dirs(run_dir))
    if not staged and (run_dir / "dataset").is_dir():
        staged = _collect([(run_dir / "dataset", 1)])
    if staged:
        found = (staged, SOURCE_STAGED)
    elif kept_dir is not None:
        kept = _collect([(Path(kept_dir), 1)])
        if kept:
            found = (kept, SOURCE_KEPT)
    if found is None:
        return {}, None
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
    run_dir: Path, checkpoint_dir: Path, *, kept_dir: Path | None = None,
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

    dirs, source = tag_frequency_for_run(run_dir, kept_dir=kept_dir)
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
