"""End-to-end CLI tests using typer.testing."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from neme_anima.cli import app
from neme_anima.storage.project import Project

runner = CliRunner()


def _write_tiny_safetensors(path: Path) -> None:
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
    }
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"DATA")


def _read_safetensors_metadata(path: Path) -> dict[str, str]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return header["__metadata__"]


def test_project_create_makes_folder(tmp_path: Path):
    target = tmp_path / "newproj"
    result = runner.invoke(app, ["project", "create", str(target), "--name", "newproj"])
    assert result.exit_code == 0, result.output
    assert (target / "project.json").exists()
    p = Project.load(target)
    assert p.name == "newproj"


def test_project_add_video_appends_source(tmp_path: Path):
    Project.create(tmp_path / "p", name="p")
    fake = tmp_path / "ep01.mkv"
    fake.write_bytes(b"")
    result = runner.invoke(app, ["project", "add-video", str(tmp_path / "p"), str(fake)])
    assert result.exit_code == 0, result.output
    p = Project.load(tmp_path / "p")
    assert len(p.sources) == 1


def test_project_add_manga_takes_page_folder(tmp_path: Path):
    Project.create(tmp_path / "p", name="p")
    pages = tmp_path / "Vol.01"
    pages.mkdir()
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(pages / "001.png")
    result = runner.invoke(app, ["project", "add-manga", str(tmp_path / "p"), str(pages)])
    assert result.exit_code == 0, result.output
    p = Project.load(tmp_path / "p")
    assert p.video_stem(0) == "Vol.01"


def test_project_add_manga_rejects_folder_without_pages(tmp_path: Path):
    Project.create(tmp_path / "p", name="p")
    (tmp_path / "empty").mkdir()
    result = runner.invoke(
        app, ["project", "add-manga", str(tmp_path / "p"), str(tmp_path / "empty")],
    )
    assert result.exit_code == 1
    assert "no page images" in result.output


def test_project_add_manga_rejects_a_video(tmp_path: Path):
    Project.create(tmp_path / "p", name="p")
    (tmp_path / "ep01.mkv").write_bytes(b"")
    result = runner.invoke(
        app, ["project", "add-manga", str(tmp_path / "p"), str(tmp_path / "ep01.mkv")],
    )
    assert result.exit_code == 1
    assert "add-video" in result.output


def test_project_add_ref_appends(tmp_path: Path):
    Project.create(tmp_path / "p", name="p")
    img = tmp_path / "r.png"
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(img)
    result = runner.invoke(app, ["project", "add-ref", str(tmp_path / "p"), str(img)])
    assert result.exit_code == 0, result.output
    p = Project.load(tmp_path / "p")
    assert len(p.refs) == 1


def test_project_create_rejects_existing(tmp_path: Path):
    target = tmp_path / "exists"
    target.mkdir()
    result = runner.invoke(app, ["project", "create", str(target), "--name", "x"])
    assert result.exit_code != 0


def test_project_tag_loras_tags_existing_run(tmp_path: Path):
    project = Project.create(tmp_path / "p", name="Project Name")
    ckpt = project.training_runs_dir / "run1" / "epoch1"
    ckpt.mkdir(parents=True)
    weights = ckpt / "adapter_model.safetensors"
    _write_tiny_safetensors(weights)

    result = runner.invoke(
        app, ["project", "tag-loras", str(project.root), "--run", "run1"],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["tagged_count"] == 1
    meta = _read_safetensors_metadata(weights)
    assert meta["neme_anima_generated_by"] == "neme-anima"
    assert meta["neme_anima_project_name"] == "Project Name"
    assert meta["neme_anima_checkpoint"] == "epoch1"


def _seed_src_with_character(src_root: Path) -> None:
    from neme_anima.storage.metadata import FrameRecord, MetadataLog
    from neme_anima.storage.project import Project

    p = Project.create(src_root, name="src")
    p.add_character(name="Sora", slug="sora")
    (p.kept_dir / "ep01__a.png").write_bytes(b"\x89PNG")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename="ep01__a", kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0.0,
        sharpness=0.0, visibility=0.0, aspect=1.0, score=0.0,
        video_stem="ep01", character_slug="sora",
    ))


def test_character_copy_cli(tmp_path):
    from neme_anima.storage.project import Project

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _seed_src_with_character(src)
    Project.create(dst, name="dst")

    res = subprocess.run(
        [sys.executable, "-m", "neme_anima.cli",
         "character", "copy", str(src), "sora", str(dst)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, (res.stdout + res.stderr)
    payload = json.loads(res.stdout)
    assert payload["character_slug"] == "sora"
    assert "ep01__a" in payload["frames_added"]

    dst_proj = Project.load(dst)
    assert dst_proj.character_by_slug("sora") is not None


def test_character_copy_cli_dry_run(tmp_path):
    from neme_anima.storage.project import Project

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _seed_src_with_character(src)
    Project.create(dst, name="dst")

    res = subprocess.run(
        [sys.executable, "-m", "neme_anima.cli",
         "character", "copy", str(src), "sora", str(dst), "--dry-run"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, (res.stdout + res.stderr)
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert Project.load(dst).character_by_slug("sora") is None


def test_project_extract_batch_and_resume(tmp_path: Path, monkeypatch):
    from neme_anima import pipeline_batch

    p = Project.create(tmp_path / "proj", name="proj")
    for name in ("a", "b"):
        v = tmp_path / f"{name}.mp4"
        v.write_bytes(b"")
        p.add_source(v)

    calls: list[dict] = []

    def fake_batch(**kwargs):
        calls.append(kwargs)
        st = pipeline_batch.new_batch_state(kwargs["project"], [0, 1])
        st.phase = "done"
        return st

    monkeypatch.setattr(pipeline_batch, "run_extract_batch", fake_batch)
    r = runner.invoke(app, ["project", "extract", str(p.root), "--batch"])
    assert r.exit_code == 0, r.output
    assert calls[-1]["source_indices"] == [0, 1]

    r = runner.invoke(app, ["project", "extract", str(p.root), "--resume"])
    assert r.exit_code == 0, r.output
    assert calls[-1]["resume"] is True

    r = runner.invoke(app, ["project", "extract", str(p.root), "--resume", "-v", "a"])
    assert r.exit_code == 1
