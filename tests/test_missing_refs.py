"""A reference image deleted outside the UI must not crash extraction."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from neme_anima.pipeline import _refs_by_character
from neme_anima.storage.project import Project


def test_refs_whose_file_is_gone_are_skipped(tmp_path: Path):
    p = Project.create(tmp_path / "p", name="p")
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
        p.add_ref(tmp_path / name)
    vid = tmp_path / "ep01.mkv"
    vid.write_bytes(b"")
    p.add_source(vid)
    gone = Path(p.refs[0].path)
    gone.unlink()
    refs = _refs_by_character(p, 0)[p.characters[0].slug]
    assert refs == [Path(p.refs[1].path)]


def _kept_frame(p: Project, name: str, slug: str) -> None:
    from neme_anima.storage.metadata import FrameRecord, MetadataLog

    p.kept_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(p.kept_dir / f"{name}.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=name, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 8, 8), ccip_distance=0.1, sharpness=0,
        visibility=0, aspect=1, score=0, video_stem="ep01", character_slug=slug,
    ))


def test_extract_with_every_ref_file_gone_fails_before_wiping(tmp_path: Path):
    import pytest

    from neme_anima import pipeline

    p = Project.create(tmp_path / "p", name="p")
    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    p.add_ref(tmp_path / "a.png")
    vid = tmp_path / "ep01.mkv"
    vid.write_bytes(b"")
    p.add_source(vid)
    _kept_frame(p, "ep01__s000_t000_f000001", p.characters[0].slug)
    Path(p.refs[0].path).unlink()
    with pytest.raises(ValueError, match="missing"):
        pipeline.run_extract(project=p, source_idx=0, release_models=False)
    assert (p.kept_dir / "ep01__s000_t000_f000001.png").is_file()


def test_character_whose_ref_files_are_gone_keeps_its_frames(tmp_path: Path):
    from neme_anima.pipeline import _preserve_set_from_refs_by_slug

    p = Project.create(tmp_path / "p", name="p")
    mio = p.add_character(name="Mio")
    for name, slug in (("a.png", p.characters[0].slug), ("b.png", mio.slug)):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
        p.add_ref(tmp_path / name, character_slug=slug)
    vid = tmp_path / "ep01.mkv"
    vid.write_bytes(b"")
    p.add_source(vid)
    Path(p.characters[1].refs[0].path).unlink()
    refs = _refs_by_character(p, 0)
    assert refs[mio.slug] == []
    assert _preserve_set_from_refs_by_slug(p, refs) == {mio.slug}
