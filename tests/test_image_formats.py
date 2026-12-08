"""Image formats beyond PNG/JPEG/WebP: AVIF, JPEG XL, TIFF, JPEG 2000.

The ``.jxl`` fixtures were made with libjxl's ``cjxl`` (not Pillow):
``page_from_jpeg.jxl`` is ``page.jpg`` recompressed losslessly
(``--lossless_jpeg=1``, the kind found in comic archives), ``grey.jxl`` and
``grey16.jxl`` are lossless copies of ``grey.png`` and the 16-bit
``grey16.png``.
"""

from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neme_anima.imageformats import READABLE_EXTENSIONS, to_rgb
from neme_anima.pages import PageSequence, list_pages
from neme_anima.storage.adopt import adopt_untracked_kept
from neme_anima.storage.metadata import MetadataLog
from neme_anima.storage.project import Project

FIX = Path(__file__).parent / "fixtures" / "images"


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(to_rgb(im))


def _pattern(w: int = 32, h: int = 24) -> Image.Image:
    y, x = np.mgrid[0:h, 0:w]
    return Image.fromarray(
        np.stack([x * 8, y * 10, (x + y) * 4], -1).astype(np.uint8), "RGB",
    )


def _encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


# (extension, format, save kwargs, lossless)
PILLOW_WRITTEN = [
    (".avif", "AVIF", {"quality": 95}, False),
    (".tif", "TIFF", {}, True),
    (".tiff", "TIFF", {"compression": "tiff_deflate"}, True),
    (".jp2", "JPEG2000", {"irreversible": False}, True),
    (".jxl", "JXL", {"lossless": True}, True),
    (".webp", "WEBP", {"lossless": True}, True),
]

# (fixture, the file it must decode to, exactly)
CJXL_FIXTURES = [
    ("page_from_jpeg.jxl", "page.jpg"),
    ("grey.jxl", "grey.png"),
]


def test_every_new_format_is_readable():
    for ext in (".avif", ".jxl", ".tif", ".tiff", ".jp2"):
        assert ext in READABLE_EXTENSIONS


@pytest.mark.parametrize(("ext", "fmt", "kw", "lossless"), PILLOW_WRITTEN)
@pytest.mark.parametrize("container", ["folder", "cbz"])
def test_page_in_each_format_decodes(tmp_path: Path, ext, fmt, kw, lossless, container):
    src = _pattern()
    data = _encode(src, fmt, **kw)
    if container == "folder":
        path = tmp_path / "Vol.01"
        path.mkdir()
        (path / f"001{ext}").write_bytes(data)
    else:
        path = tmp_path / "Vol.01.cbz"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(f"001{ext}", data)
    assert list_pages(path) == [f"001{ext}"]
    got = PageSequence(path).get(0)
    want = np.asarray(src)
    assert got.shape == want.shape and got.dtype == np.uint8
    if lossless:
        assert np.array_equal(got, want)
    else:
        assert np.abs(got.astype(int) - want).mean() < 6


@pytest.mark.parametrize("container", ["folder", "cbz"])
def test_cjxl_made_pages_decode_exactly(tmp_path: Path, container):
    names = [f"{i:03d}.jxl" for i in range(len(CJXL_FIXTURES))]
    if container == "folder":
        path = tmp_path / "Vol.01"
        path.mkdir()
        for n, (fix, _) in zip(names, CJXL_FIXTURES, strict=True):
            (path / n).write_bytes((FIX / fix).read_bytes())
    else:
        path = tmp_path / "Vol.01.cbz"
        with zipfile.ZipFile(path, "w") as z:
            for n, (fix, _) in zip(names, CJXL_FIXTURES, strict=True):
                z.writestr(n, (FIX / fix).read_bytes())
    seq = PageSequence(path)
    assert seq.pages == names
    for i, (_, original) in enumerate(CJXL_FIXTURES):
        assert np.array_equal(seq.get(i), _rgb(FIX / original))


def test_cbz_mixing_jxl_with_other_pages_keeps_reading_order(tmp_path: Path):
    path = tmp_path / "Vol.02.cbz"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Ch.10/001.png", _encode(_pattern(), "PNG"))
        z.writestr("Ch.2/001.jxl", (FIX / "page_from_jpeg.jxl").read_bytes())
        z.writestr("Ch.2/002.avif", _encode(_pattern(), "AVIF"))
    seq = PageSequence(path)
    assert seq.pages == ["Ch.2/001.jxl", "Ch.2/002.avif", "Ch.10/001.png"]
    assert np.array_equal(seq.get(0), _rgb(FIX / "page.jpg"))


def test_16_bit_page_is_scaled_not_clipped(tmp_path: Path):
    expected = np.round(np.asarray(Image.open(FIX / "grey16.png"), dtype=float) / 257)
    path = tmp_path / "Vol.03.cbz"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("001.jxl", (FIX / "grey16.jxl").read_bytes())
    got = PageSequence(path).get(0)
    assert np.array_equal(got[..., 0], expected)
    # Pillow's plain convert clips 16-bit values: the reason to_rgb exists.
    with Image.open(FIX / "grey16.png") as im:
        assert not np.array_equal(np.asarray(im.convert("RGB"))[..., 0], expected)


@pytest.mark.parametrize("ext", [".jxl", ".avif", ".tif"])
def test_hand_added_frame_in_new_format_is_adopted_as_png(tmp_path: Path, ext):
    p = Project.create(tmp_path / "p", name="p")
    fmt = {".jxl": "JXL", ".avif": "AVIF", ".tif": "TIFF"}[ext]
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    (p.kept_dir / f"mine{ext}").write_bytes(_encode(_pattern(), fmt))
    old = time.time() - 3600
    os.utime(p.kept_dir / f"mine{ext}", (old, old))
    assert adopt_untracked_kept(p) == ["mine"]
    assert (p.kept_dir / "mine.png").exists()
    assert not (p.kept_dir / f"mine{ext}").exists()
    recs = {r.filename: r for r in MetadataLog(p.metadata_path).iter_records()}
    assert recs["mine"].bbox == (0, 0, 32, 24)


def test_jxl_ref_is_stored_as_png(tmp_path: Path):
    p = Project.create(tmp_path / "p", name="p")
    r = p.add_ref_bytes("mio.jxl", (FIX / "page_from_jpeg.jxl").read_bytes())
    assert Path(r.path).name == "mio.png"
    assert np.array_equal(_rgb(Path(r.path)), _rgb(FIX / "page.jpg"))


def test_browser_viewable_ref_is_stored_as_given(tmp_path: Path):
    p = Project.create(tmp_path / "p", name="p")
    data = _encode(_pattern(), "AVIF")
    r = p.add_ref_bytes("mio.avif", data)
    assert Path(r.path).name == "mio.avif"
    assert Path(r.path).read_bytes() == data


def test_jxl_dropped_into_frames_is_saved_as_png(tmp_path: Path):
    from neme_anima.server.api.frames import _process_uploaded_image

    p = Project.create(tmp_path / "p", name="p")
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    png, w, h, _ = _process_uploaded_image(
        p, (FIX / "page_from_jpeg.jxl").read_bytes(), "drop.jxl",
    )
    assert png.suffix == ".png" and (w, h) == (32, 24)
    assert np.array_equal(_rgb(png), _rgb(FIX / "page.jpg"))


@pytest.mark.parametrize("ext", [".jxl", ".avif"])
def test_training_stages_hand_added_frame_without_opening_frames_tab(tmp_path: Path, ext):
    """A .jxl/.avif copied into kept/ by hand is trained on even when a run
    starts before anything else has adopted it."""
    from neme_anima import training

    p = Project.create(tmp_path / "p", name="p")
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    fmt = {".jxl": "JXL", ".avif": "AVIF"}[ext]
    (p.kept_dir / f"mine{ext}").write_bytes(_encode(_pattern(), fmt))
    (p.kept_dir / "mine.txt").write_text("1girl\n", encoding="utf-8")
    old = time.time() - 3600
    for f in p.kept_dir.iterdir():
        os.utime(f, (old, old))
    dest = tmp_path / "ds"
    info = training.build_dataset_staging(p, dest)
    assert info["images"] == 1
    assert (dest / "mine.png").exists()
    assert (dest / "mine.txt").read_text(encoding="utf-8") == "1girl\n"
    assert not list(dest.glob(f"*{ext}"))


def test_multi_character_staging_matches_preview_for_hand_added_jxl(tmp_path: Path):
    """In a multi-character project a hand-added file is adopted as Unsorted:
    staging leaves it out exactly as the dataset preview counts it."""
    from neme_anima import training

    p = Project.create(tmp_path / "p", name="p")
    p.add_character(name="Mio")
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    (p.kept_dir / "mine.jxl").write_bytes(_encode(_pattern(), "JXL"))
    (p.kept_dir / "mine.txt").write_text("1girl\n", encoding="utf-8")
    old = time.time() - 3600
    for f in p.kept_dir.iterdir():
        os.utime(f, (old, old))
    dest = tmp_path / "ds"
    training.build_dataset_staging(p, dest)
    summary = training.dataset_preview(p)
    assert (p.kept_dir / "mine.png").exists()
    assert (summary["total_images"], summary["unsorted_images"]) == (0, 1)
    # Staged under __unsorted__, but no [[directory]] block points there.
    toml = training.render_dataset_toml(p, dataset_root=dest)
    assert "__unsorted__" not in toml
