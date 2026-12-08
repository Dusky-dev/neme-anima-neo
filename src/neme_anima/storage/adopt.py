"""Adopt images placed in ``kept/`` outside the UI.

Training stages every image in ``kept/``, but the Frames tab, moves, crops,
deletes and per-character ownership all go through ``metadata.jsonl``. An
image copied in by hand (or moved back from ``rejected/``) had no kept
record, so it was trained on but never shown. :func:`adopt_untracked_kept`
gives each such image an ordinary kept record, the same shape a UI upload
gets, so every view agrees again.

- Owner: the only character in a one-character project (training already
  treats the file as that character's), otherwise :data:`UNSORTED_SLUG`,
  which the Frames tab shows under "Unsorted" until the user moves it.
- ``video_stem`` is ``custom_uploads``, like a UI upload: an adopted file is
  never wiped by a video's Extract, which keeps untracked files too.
- Every other readable format (``.jpg``, ``.webp``, ``.avif``, ``.jxl``,
  ``.tif`` …, see :mod:`neme_anima.imageformats`) is converted to PNG (the
  image, crop, dedup and delete paths are PNG-only); the original is removed
  only once the PNG is written. A JPEG next to a PNG of the same name is
  left alone.
- Captions (``.txt``) are never read or written.
- A file modified in the last :data:`SETTLE_SECONDS`, or one that can't be
  decoded yet, is skipped and picked up on a later call. Extract and
  uploads write the image just before its record: adopting in that gap
  would append an Unsorted record after the real one, and the log is
  last-write-wins. Calling it again adopts nothing new.
- Calls are serialised (the Frames tab, the dataset preview, the start of a
  training run and its dataset staging all call it, some from
  worker threads), so two at once can't adopt a file twice.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from neme_anima.imageformats import READABLE_EXTENSIONS, to_rgb
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import CROP_SUFFIX, Project

# Not a slug any character can get (slugs are [a-z0-9-]).
UNSORTED_SLUG = "__unsorted__"
CUSTOM_VIDEO_STEM = "custom_uploads"
_CONVERTIBLE = READABLE_EXTENSIONS - {".png"}
SETTLE_SECONDS = 3.0
_LOCK = threading.Lock()


def _to_png(src: Path, dest: Path) -> tuple[int, int] | None:
    from PIL import Image

    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        with Image.open(src) as im:
            im = to_rgb(im)
            im.save(tmp, format="PNG")
            size = im.size
        os.replace(tmp, dest)
    except Exception:  # noqa: BLE001 — unreadable or half-copied: try later
        tmp.unlink(missing_ok=True)
        return None
    src.unlink(missing_ok=True)
    return size


def _png_size(path: Path) -> tuple[int, int] | None:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except Exception:  # noqa: BLE001
        return None


def adopt_untracked_kept(project: Project) -> list[str]:
    """Record every untracked image in ``kept/``; return the adopted stems."""
    with _LOCK:
        return _adopt(project)


def _settled(f: Path, now: float) -> bool:
    try:
        age = now - f.stat().st_mtime
    except OSError:
        return False
    # A date in the future (unzipped archive, NAS clock skew) isn't a file
    # being written right now; don't hide it until this clock catches up.
    return age >= SETTLE_SECONDS or age < -SETTLE_SECONDS


def _adopt(project: Project) -> list[str]:
    kept = project.kept_dir
    if not kept.is_dir():
        return []
    log = MetadataLog(project.metadata_path)
    last_kept: dict[str, bool] = {}
    for rec in log.iter_records():
        last_kept[rec.filename] = rec.kept

    files = sorted(f for f in kept.iterdir() if f.is_file() and not f.name.startswith("."))
    pngs = {f.stem for f in files if f.suffix == ".png"}
    owner = project.characters[0].slug if len(project.characters) == 1 else UNSORTED_SLUG
    adopted: list[str] = []
    now = time.time()
    for f in files:
        stem, suffix = f.stem, f.suffix.lower()
        if stem.endswith(CROP_SUFFIX) or last_kept.get(stem) is True:
            continue
        if not _settled(f, now):
            continue
        if suffix == ".png":
            size = _png_size(f)
        elif suffix in _CONVERTIBLE and stem not in pngs:
            size = _to_png(f, kept / f"{stem}.png")
            if size is not None:
                pngs.add(stem)
        else:
            continue
        if size is None:
            continue
        w, h = size
        log.append(FrameRecord(
            filename=stem, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
            timestamp_seconds=0.0, bbox=(0, 0, w, h), ccip_distance=0.0,
            sharpness=0.0, visibility=0.0, aspect=(w / h) if h else 1.0,
            score=0.0, video_stem=CUSTOM_VIDEO_STEM, character_slug=owner,
        ))
        last_kept[stem] = True
        adopted.append(stem)
    return adopted
