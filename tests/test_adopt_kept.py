"""Images placed in kept/ outside the UI get a metadata record, so the Frames
tab shows what training uses."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from PIL import Image

from neme_anima.storage.adopt import UNSORTED_SLUG, adopt_untracked_kept
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project


def _img(path: Path, size=(40, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 20, 30)).save(path)


def _settle(project: Project) -> None:
    """Backdate everything in kept/ past adoption's "still being written"
    window, as if the files had been copied in a while ago."""
    old = time.time() - 3600
    for f in project.kept_dir.iterdir():
        os.utime(f, (old, old))


def _records(project: Project) -> dict[str, FrameRecord]:
    out: dict[str, FrameRecord] = {}
    for r in MetadataLog(project.metadata_path).iter_records():
        out[r.filename] = r
    return out


def _project(tmp_path: Path, *chars: str) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    for name in chars:
        p.add_character(name=name)
    return p


def test_untracked_png_is_adopted_for_the_only_character(tmp_path: Path):
    p = _project(tmp_path)
    _img(p.kept_dir / "mine.png")
    (p.kept_dir / "mine.txt").write_text("1girl, hand written\n")
    _settle(p)
    assert adopt_untracked_kept(p) == ["mine"]
    rec = _records(p)["mine"]
    assert rec.kept and rec.character_slug == p.characters[0].slug
    assert rec.video_stem == "custom_uploads"
    assert rec.bbox == (0, 0, 40, 30)
    # The hand-written caption is left exactly as it was.
    assert (p.kept_dir / "mine.txt").read_text() == "1girl, hand written\n"


def test_multi_character_project_adopts_as_unsorted(tmp_path: Path):
    p = _project(tmp_path, "Mio")
    _img(p.kept_dir / "x.png")
    _settle(p)
    adopt_untracked_kept(p)
    assert _records(p)["x"].character_slug == UNSORTED_SLUG
    assert UNSORTED_SLUG not in {c.slug for c in p.characters}


def test_jpg_and_webp_are_converted_to_png(tmp_path: Path):
    p = _project(tmp_path)
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), (200, 0, 0)).save(p.kept_dir / "a.jpg")
    Image.new("RGB", (8, 6), (0, 200, 0)).save(p.kept_dir / "b.webp")
    (p.kept_dir / "a.txt").write_text("caption a\n")
    _settle(p)
    assert sorted(adopt_untracked_kept(p)) == ["a", "b"]
    assert (p.kept_dir / "a.png").is_file() and not (p.kept_dir / "a.jpg").exists()
    assert (p.kept_dir / "b.png").is_file() and not (p.kept_dir / "b.webp").exists()
    assert (p.kept_dir / "a.txt").read_text() == "caption a\n"


def test_jpg_next_to_a_png_of_the_same_name_is_left_alone(tmp_path: Path):
    p = _project(tmp_path)
    _img(p.kept_dir / "a.png")
    Image.new("RGB", (8, 6)).save(p.kept_dir / "a.jpg")
    _settle(p)
    assert adopt_untracked_kept(p) == ["a"]
    assert (p.kept_dir / "a.jpg").is_file()


def test_file_whose_last_record_says_rejected_is_adopted(tmp_path: Path):
    p = _project(tmp_path)
    _img(p.kept_dir / "ep01__s000_t000_f000001.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename="ep01__s000_t000_f000001", kept=False, scene_idx=0, tracklet_id=0,
        frame_idx=1, timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0.3,
        sharpness=0, visibility=0, aspect=1, score=0, video_stem="ep01",
        character_slug=p.characters[0].slug,
    ))
    _settle(p)
    assert adopt_untracked_kept(p) == ["ep01__s000_t000_f000001"]
    assert _records(p)["ep01__s000_t000_f000001"].kept


def test_tracked_files_crop_derivatives_and_broken_files_are_skipped(tmp_path: Path):
    p = _project(tmp_path)
    _img(p.kept_dir / "a.png")
    _img(p.kept_dir / "a_crop.png")
    (p.kept_dir / "a.crop.json").write_text("{}")
    (p.kept_dir / "half.png").write_bytes(b"\x89PNG\r\n\x1a\n")  # still copying
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename="a", kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0, sharpness=0,
        visibility=0, aspect=1, score=0, video_stem="custom_uploads",
        character_slug=p.characters[0].slug,
    ))
    _settle(p)
    assert adopt_untracked_kept(p) == []
    assert "half" not in _records(p)


def test_adoption_is_idempotent(tmp_path: Path):
    p = _project(tmp_path)
    _img(p.kept_dir / "a.png")
    _settle(p)
    adopt_untracked_kept(p)
    _settle(p)
    assert adopt_untracked_kept(p) == []
    lines = p.metadata_path.read_text().strip().splitlines()
    assert len(lines) == 1


def test_adopted_file_still_survives_a_video_wipe(tmp_path: Path):
    """Before adoption Extract keeps untracked files named like a video's
    frames; adoption must not make them wipeable."""
    from neme_anima.pipeline import _wipe_outputs_for_stem

    p = _project(tmp_path)
    _img(p.kept_dir / "ep01__mine.png")
    _settle(p)
    adopt_untracked_kept(p)
    _wipe_outputs_for_stem(p, "ep01", preserve_owned_by=set())
    assert (p.kept_dir / "ep01__mine.png").is_file()


def test_multi_character_preview_counts_only_what_trains(tmp_path: Path):
    """Unsorted frames are staged but no [[directory]] block points at them,
    so the summary must not count them as training images."""
    from neme_anima import training

    p = _project(tmp_path, "Mio")
    _img(p.kept_dir / "x.png")
    _img(p.kept_dir / "y.png")
    _settle(p)
    adopt_untracked_kept(p)
    p2 = p.kept_dir / "z.png"
    _img(p2)
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename="z", kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0, sharpness=0,
        visibility=0, aspect=1, score=0, video_stem="custom_uploads", character_slug="mio",
    ))
    preview = training.dataset_preview(p)
    assert preview["total_images"] == 1
    assert preview["unsorted_images"] == 2

    staged = training.build_dataset_staging(p, tmp_path / "stage")
    toml = training.render_dataset_toml(p, dataset_root=tmp_path / "stage")
    dirs = [ln for ln in toml.splitlines() if ln.startswith("path")]
    assert len(dirs) == 1 and dirs[0].rstrip('"').endswith("/stage/mio")
    assert staged["images"] == 3  # staged, but only mio's directory is trained


def test_a_file_still_being_written_is_left_for_later(tmp_path: Path):
    """Extract and uploads write the image before its record. A frame
    adopted in that gap would get an Unsorted record that outlives the real
    one, so fresh files wait for a later call."""
    p = _project(tmp_path, "Mio")
    _img(p.kept_dir / "ep01__s000_t000_f000001.png")
    assert adopt_untracked_kept(p) == []
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename="ep01__s000_t000_f000001", kept=True, scene_idx=0, tracklet_id=0,
        frame_idx=1, timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0.1,
        sharpness=0, visibility=0, aspect=1, score=0, video_stem="ep01",
        character_slug="mio",
    ))
    _settle(p)
    assert adopt_untracked_kept(p) == []
    assert _records(p)["ep01__s000_t000_f000001"].character_slug == "mio"


def test_concurrent_calls_adopt_each_file_once(tmp_path: Path):
    p = _project(tmp_path)
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    for i in range(30):
        Image.new("RGB", (8, 6)).save(p.kept_dir / f"x{i}.jpg")
    _settle(p)
    threads = [threading.Thread(target=adopt_untracked_kept, args=(p,)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = p.metadata_path.read_text().strip().splitlines()
    assert len(lines) == 30
    assert sorted(f.name for f in p.kept_dir.iterdir()) == sorted(f"x{i}.png" for i in range(30))


def test_a_file_dated_in_the_future_is_not_held_back(tmp_path: Path):
    """Unzipped archives and NAS copies can carry an mtime ahead of this
    clock; waiting for it to "settle" would hide the file for hours."""
    p = _project(tmp_path)
    _img(p.kept_dir / "from_zip.png")
    future = time.time() + 3 * 3600
    os.utime(p.kept_dir / "from_zip.png", (future, future))
    assert adopt_untracked_kept(p) == ["from_zip"]
