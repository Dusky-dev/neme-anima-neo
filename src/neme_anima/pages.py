"""Manga / comic page sources.

A page source is either a folder of page images or a ``.cbz`` / ``.zip``
archive of them. :class:`PageSequence` reads it with the same interface as
:class:`neme_anima.video.Video` (``fps``, ``num_frames``, ``get``,
``get_batch``, ``iter_frames``) so identification, frame selection and
cropping work on it unchanged: page *i* is "frame" *i* at 1 fps.

Pages differ in size, so ``get_batch`` returns a list of arrays rather than
one stacked array. Callers only ever iterate over it.
"""

from __future__ import annotations

import re
import zipfile
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from neme_anima.imageformats import READABLE_EXTENSIONS, to_rgb

IMAGE_EXTENSIONS = READABLE_EXTENSIONS
ARCHIVE_EXTENSIONS = frozenset({".cbz", ".zip"})
# Comic formats we can't read (no rar / 7z / PDF / EPUB dependency). Refused
# with a hint instead of falling through to the video decoder.
UNSUPPORTED_COMIC_EXTENSIONS = frozenset({".cbr", ".rar", ".cb7", ".7z", ".pdf", ".epub"})

# Decoded pages kept in memory. Each kept detection reads its page a few
# times (identify, frame select, crop), all for the same page in a row.
_PAGE_CACHE_SIZE = 4


def _natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _is_page_name(name: str) -> bool:
    parts = name.replace("\\", "/").split("/")
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    return Path(parts[-1]).suffix.lower() in IMAGE_EXTENSIONS


def is_page_source(path: Path | str) -> bool:
    """True for a folder (of page images) or a comic archive."""
    p = Path(path)
    return p.suffix.lower() in ARCHIVE_EXTENSIONS or p.is_dir()


def list_pages(path: Path | str) -> list[str]:
    """Page names in reading order, as paths relative to the folder (or
    archive members), so a volume folder of chapter folders works. Sorted
    naturally (``Ch.2`` before ``Ch.10``). Hidden files and folders,
    ``__MACOSX`` and non-images are skipped."""
    p = Path(path)
    if p.suffix.lower() in ARCHIVE_EXTENSIONS:
        with zipfile.ZipFile(p) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir()]
    else:
        names = [f.relative_to(p).as_posix() for f in p.rglob("*") if f.is_file()]
    return sorted((n for n in names if _is_page_name(n)), key=_natural_key)


class PageSequence:
    """Random-access page reader returning RGB uint8 arrays."""

    fps = 1.0

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.is_archive = self.path.suffix.lower() in ARCHIVE_EXTENSIONS
        self.pages = list_pages(self.path)
        if not self.pages:
            raise ValueError(f"no page images in {self.path}")
        self.num_frames = len(self.pages)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    @property
    def duration_seconds(self) -> float:
        return float(self.num_frames)

    def __len__(self) -> int:
        return self.num_frames

    def _decode(self, idx: int) -> np.ndarray:
        name = self.pages[idx]
        if self.is_archive:
            with zipfile.ZipFile(self.path) as z, z.open(name) as f:
                img = Image.open(f)
                img.load()
        else:
            img = Image.open(self.path / name)
            img.load()
        return np.asarray(to_rgb(img), dtype=np.uint8)

    def get(self, idx: int) -> np.ndarray:
        if idx < 0 or idx >= self.num_frames:
            raise IndexError(idx)
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        arr = self._decode(idx)
        self._cache[idx] = arr
        while len(self._cache) > _PAGE_CACHE_SIZE:
            self._cache.popitem(last=False)
        return arr

    def get_batch(self, indices: list[int]) -> list[np.ndarray]:
        return [self.get(i) for i in indices]

    def iter_frames(
        self, start: int = 0, end: int | None = None, stride: int = 1,
        batch_size: int = 1,
    ) -> Iterator[tuple[int, np.ndarray]]:
        end = self.num_frames if end is None else min(end, self.num_frames)
        for i in range(start, end, max(1, stride)):
            yield i, self.get(i)


def open_source(path: Path | str):
    """A :class:`PageSequence` for a page source, else a ``Video``."""
    if not Path(path).exists():
        raise FileNotFoundError(f"source missing: {path}")
    if is_page_source(path):
        return PageSequence(path)
    from neme_anima.video import Video
    return Video(Path(path))
