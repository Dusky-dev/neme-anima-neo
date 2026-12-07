"""One-character LoRA runs out of a multi-character project: staging,
dataset.toml, preview, run-scope persistence, provenance metadata and the
runner's resume path."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from neme_anima import training
from neme_anima.server.events import Broadcaster
from neme_anima.server.training_runner import TrainingManager
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import DEFAULT_CHARACTER_SLUG, Project


def _seed_kept(project: Project, *, filename: str, character_slug: str, tags: str = "x") -> None:
    png = project.kept_dir / f"{filename}.png"
    Image.new("RGB", (8, 8), (5, 5, 5)).save(png)
    png.with_suffix(".txt").write_text(f"{tags}\n", encoding="utf-8")
    MetadataLog(project.metadata_path).append(FrameRecord(
        filename=filename, kept=True,
        scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 8, 8),
        ccip_distance=0.05, sharpness=1.0, visibility=1.0, aspect=1.0,
        score=0.9, video_stem="ep01", character_slug=character_slug,
    ))


@pytest.fixture
def duo(tmp_path: Path) -> Project:
    project = Project.create(tmp_path / "p", name="duo")
    project.add_character(name="Mio")
    project.characters[0].trigger_token = "yui_tr"
    project.character_by_slug("mio").trigger_token = "mio_tr"
    project.save()
    for i in range(3):
        _seed_kept(project, filename=f"yui_{i}", character_slug=DEFAULT_CHARACTER_SLUG, tags="smile")
    for i in range(2):
        _seed_kept(project, filename=f"mio_{i}", character_slug="mio", tags="frown")
    return Project.load(project.root)


def test_scoped_staging_is_flat_and_only_that_character(duo: Project, tmp_path: Path):
    dest = tmp_path / "stage"
    info = training.build_dataset_staging(duo, dest, character_slug="mio")
    assert info["images"] == 2
    assert sorted(p.name for p in dest.glob("*.png")) == ["mio_0.png", "mio_1.png"]
    assert not any(p.is_dir() for p in dest.iterdir())
    # Only that character's trigger is applied.
    assert (dest / "mio_0.txt").read_text(encoding="utf-8").startswith("mio_tr, frown")


def test_scoped_dataset_toml_single_block_no_balancing(duo: Project, tmp_path: Path):
    staged = tmp_path / "stage"
    text = training.render_dataset_toml(duo, dataset_root=staged, character_slug="mio")
    assert text.count("[[directory]]") == 1
    assert f'path = "{staged.resolve()}"' in text
    assert "num_repeats = 1\n" in text
    assert "Mio (mio) only" in text


def test_unscoped_multi_character_unchanged(duo: Project, tmp_path: Path):
    text = training.render_dataset_toml(duo, dataset_root=tmp_path / "s")
    assert text.count("[[directory]]") == 2


def test_scoped_dataset_preview(duo: Project):
    prev = training.dataset_preview(duo, character_slug="mio")
    assert prev["total_images"] == 2
    assert all(s["filename"].startswith("mio_") for s in prev["samples"])
    assert training.dataset_preview(duo)["total_images"] == 5


def test_run_scope_round_trip(tmp_path: Path):
    assert training.read_run_scope(tmp_path) is None  # legacy run: all characters
    training.write_run_scope(tmp_path, "mio")
    assert training.read_run_scope(tmp_path) == "mio"
    training.write_run_scope(tmp_path, None)
    assert training.read_run_scope(tmp_path) is None
    (tmp_path / training.RUN_SCOPE_FILE).write_text("not json")
    assert training.read_run_scope(tmp_path) is None


def test_list_runs_reports_scope(duo: Project):
    scoped = training.new_run_dir(duo, label="character-mio")
    training.write_run_scope(scoped, "mio")
    training.new_run_dir(duo, label="all")
    runs = {r["name"]: r for r in training.list_runs(duo)}
    assert runs[scoped.name]["character_slug"] == "mio"
    assert runs[scoped.name]["character_name"] == "Mio"
    other = next(r for n, r in runs.items() if n != scoped.name)
    assert other["character_slug"] is None


def test_provenance_metadata_uses_run_scope(duo: Project):
    run_dir = training.new_run_dir(duo)
    ckpt = run_dir / "epoch1"
    ckpt.mkdir()
    meta = training.build_safetensors_provenance_metadata(duo, run_dir=run_dir, checkpoint_dir=ckpt)
    assert json.loads(meta["neme_anima_trigger_tokens"]) == {
        DEFAULT_CHARACTER_SLUG: "yui_tr", "mio": "mio_tr",
    }
    assert "neme_anima_character_slug" not in meta

    training.write_run_scope(run_dir, "mio")
    meta = training.build_safetensors_provenance_metadata(duo, run_dir=run_dir, checkpoint_dir=ckpt)
    assert meta["neme_anima_trigger_token"] == "mio_tr"
    assert json.loads(meta["neme_anima_trigger_tokens"]) == {"mio": "mio_tr"}
    assert meta["neme_anima_character_slug"] == "mio"
    assert meta["neme_anima_character_name"] == "Mio"


def test_kohya_kept_fallback_respects_scope(duo: Project):
    from neme_anima.kohya_metadata import tag_frequency_for_run

    run_dir = training.new_run_dir(duo)
    training.write_run_scope(run_dir, "mio")
    dirs, _source = tag_frequency_for_run(run_dir, project=duo)
    (group,) = dirs.values()
    assert group["img_count"] == 2
    assert "frown" in group["tags"] and "smile" not in group["tags"]


# ----- runner ---------------------------------------------------------------

FAKE_TRAINER = r"""
import sys, time
print("step: 1", flush=True)
time.sleep(30)
"""


@pytest.fixture
def runnable_duo(duo: Project, tmp_path: Path) -> Project:
    dp = tmp_path / "diffusion-pipe"
    dp.mkdir()
    (dp / "train.py").write_text("# fake")
    py = dp / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\necho 3.12\n")
    py.chmod(0o755)
    for name in ("dit", "vae", "llm"):
        (tmp_path / f"{name}.safetensors").write_bytes(b"")
    script = tmp_path / "fake_trainer.py"
    script.write_text(FAKE_TRAINER)
    cfg = duo.training
    cfg.diffusion_pipe_dir = str(dp)
    cfg.dit_path = str(tmp_path / "dit.safetensors")
    cfg.vae_path = str(tmp_path / "vae.safetensors")
    cfg.llm_path = str(tmp_path / "llm.safetensors")
    cfg.launcher_override = f"{sys.executable} {script} {{config}}"
    duo.save()
    return duo


async def _kill(mgr: TrainingManager, project: Project) -> None:
    await mgr.stop(project)
    if mgr._is_active():
        await mgr.stop(project)  # force
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 15
    while mgr._is_active():
        assert loop.time() < deadline, "run did not stop"
        await asyncio.sleep(0.05)


async def test_runner_scoped_start_then_reuse_keeps_scope(runnable_duo: Project):
    project = runnable_duo
    mgr = TrainingManager(broadcaster=Broadcaster())
    resp = await mgr.start(project, character_slug="mio")
    run_dir = Path(resp["state"]["run_dir"])
    await _kill(mgr, project)
    assert run_dir.name.endswith("-mio")
    assert training.read_run_scope(run_dir) == "mio"
    assert sorted(p.name for p in (run_dir / "dataset").glob("*.png")) == ["mio_0.png", "mio_1.png"]

    # Reusing the run dir (Continue) ignores the request and keeps "mio".
    await mgr.start(project, run_dir_name=run_dir.name)
    await _kill(mgr, project)
    assert sorted(p.name for p in (run_dir / "dataset").glob("*.png")) == ["mio_0.png", "mio_1.png"]


async def test_runner_unscoped_start_records_all(runnable_duo: Project):
    project = runnable_duo
    mgr = TrainingManager(broadcaster=Broadcaster())
    resp = await mgr.start(project)
    run_dir = Path(resp["state"]["run_dir"])
    await _kill(mgr, project)
    assert training.read_run_scope(run_dir) is None
    assert {p.name for p in (run_dir / "dataset").iterdir()} == {DEFAULT_CHARACTER_SLUG, "mio"}


async def test_runner_rejects_unknown_or_empty_character(runnable_duo: Project):
    project = runnable_duo
    project.add_character(name="Ritsu")
    mgr = TrainingManager(broadcaster=Broadcaster())
    with pytest.raises(RuntimeError, match="unknown character"):
        await mgr.start(project, character_slug="nope")
    with pytest.raises(RuntimeError, match="no kept frames"):
        await mgr.start(project, character_slug="ritsu")
    assert not mgr._is_active()
