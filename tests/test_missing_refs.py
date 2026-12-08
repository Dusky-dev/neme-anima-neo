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
