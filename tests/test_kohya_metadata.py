"""kohya-ss ``ss_*`` metadata (``neme_anima.kohya_metadata``)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from neme_anima import kohya_metadata as km
from neme_anima import training as training_lib
from neme_anima.cli import app
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project


def _png(path: Path) -> None:
    Image.new("RGB", (8, 8)).save(path)


def _frame(p: Project, stem: str, caption: str, slug: str = "default") -> None:
    _png(p.kept_dir / f"{stem}.png")
    (p.kept_dir / f"{stem}.txt").write_text(caption, encoding="utf-8")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=stem, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0.0,
        sharpness=0.0, visibility=0.0, aspect=1.0, score=0.0,
        video_stem=stem.split("__")[0], character_slug=slug,
    ))


def _stage_run(p: Project, name: str = "run1") -> Path:
    """What TrainingManager.start does before launching the trainer."""
    run_dir = p.training_runs_dir / name
    run_dir.mkdir(parents=True)
    training_lib.build_dataset_staging(p, run_dir / "dataset")
    (run_dir / "dataset.toml").write_text(
        training_lib.render_dataset_toml(p, dataset_root=run_dir / "dataset"),
    )
    (run_dir / "run.toml").write_text(training_lib.render_run_toml(
        p, run_dir=run_dir, dataset_toml_path=run_dir / "dataset.toml",
    ))
    return run_dir


def _tiny_safetensors(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}})
    raw = header.encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"DATA")


def _meta(path: Path) -> dict[str, str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))["__metadata__"]


def test_count_dir_follows_kohya_rules(tmp_path):
    d = tmp_path / "10_char"
    d.mkdir()
    _png(d / "a.png")
    (d / "a.txt").write_text("1girl, Solo ,  blue hair,,\nA girl standing.")
    _png(d / "b.png")
    (d / "b.txt").write_text("1girl, smile")
    _png(d / "c.png")  # no caption → counted as an image, no tags
    _png(d / "a_crop.png")  # derivative, not a sample
    (d / "gone.png").symlink_to(tmp_path / "missing.png")  # broken symlink
    n, freq = km.count_dir(d)
    assert n == 3
    assert freq == {"1girl": 2, "solo": 1, "blue hair": 1, "smile": 1}


def test_snapshot_and_metadata_single_character(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    p.training.rank = 16
    p.training.learning_rate = 3e-5
    p.characters[0].trigger_token = "mychar"
    p.save()
    _frame(p, "ep1__a", "1girl, solo\nnl text")
    _frame(p, "ep1__b", "1girl, smile")
    run = _stage_run(p)
    assert km.snapshot_tag_frequency(run) == run / km.SNAPSHOT_NAME

    # Captions edited after the run started must not change the LoRA's tags.
    (p.kept_dir / "ep1__a.txt").write_text("totally, different")
    # Nor may the project's *current* settings leak into an old run's keys.
    p.training.rank = 64
    p.save()

    md = km.build_kohya_metadata(run, run / "epoch5")
    assert all(isinstance(v, str) for v in md.values())
    assert json.loads(md["ss_tag_frequency"]) == {
        "dataset": {"mychar": 2, "1girl": 2, "solo": 1, "smile": 1},
    }
    assert json.loads(md["ss_dataset_dirs"]) == {"dataset": {"n_repeats": 1, "img_count": 2}}
    assert md["ss_num_train_images"] == "2"
    assert md["ss_network_dim"] == "16"
    assert md["ss_learning_rate"] == "3e-05"
    assert md["ss_epoch"] == "5"
    assert md["ss_base_model_version"] == "anima"
    assert md["ss_output_name"] == "run1"
    assert md["ss_resolution"] == "(1024, 1024)"
    assert md["ss_enable_bucket"] == "True"
    assert md["neme_anima_tag_frequency_source"] == km.SOURCE_SNAPSHOT
    assert "ss_network_module" not in md and "ss_network_alpha" not in md


def test_multi_character_dirs_and_fractional_repeats(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    p.add_character(name="Sora", slug="sora")
    p.characters[1].multiply = 1.5  # manual, fractional
    p.save()
    for i in range(3):
        _frame(p, f"ep1__d{i}", "1girl, red hair", slug="default")
    _frame(p, "ep1__s0", "1boy", slug="sora")
    run = _stage_run(p)
    km.snapshot_tag_frequency(run)
    md = km.build_kohya_metadata(run, run / "epoch1")
    dirs = json.loads(md["ss_dataset_dirs"])
    assert set(dirs) == {"default", "sora"}
    assert dirs["sora"] == {"n_repeats": 1.5, "img_count": 1}  # not truncated to 1
    assert dirs["default"]["img_count"] == 3
    total = 3 * dirs["default"]["n_repeats"] + 1 * 1.5
    assert md["ss_num_train_images"] == str(round(total))
    assert json.loads(md["ss_tag_frequency"])["sora"] == {"1boy": 1}


def test_backfill_is_frozen_after_first_use(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    _frame(p, "ep1__a", "1girl")
    run = _stage_run(p)  # an "old" run: staged, never snapshotted
    dirs, source = km.tag_frequency_for_run(run, kept_dir=p.kept_dir)
    assert source == km.SOURCE_STAGED and dirs["dataset"]["tags"] == {"1girl": 1}

    # Later caption edits and a re-extract must not change that LoRA's tags.
    (p.kept_dir / "ep1__a.txt").write_text("something, else")
    import shutil
    shutil.rmtree(run / "dataset")
    assert km.tag_frequency_for_run(run, kept_dir=p.kept_dir) == (dirs, source)
    md = km.build_kohya_metadata(run, run / "epoch1", kept_dir=p.kept_dir)
    assert json.loads(md["ss_tag_frequency"]) == {"dataset": {"1girl": 1}}
    assert md["neme_anima_tag_frequency_source"] == km.SOURCE_STAGED


def test_kept_fallback_and_nothing_at_all(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    _frame(p, "ep1__a", "1girl")
    run = p.training_runs_dir / "nodata"
    run.mkdir(parents=True)  # no dataset.toml, no staged dir
    dirs, source = km.tag_frequency_for_run(run, kept_dir=p.kept_dir)
    assert source == km.SOURCE_KEPT and dirs["kept"]["tags"] == {"1girl": 1}

    empty = Project.create(tmp_path / "e", name="e")
    r2 = empty.training_runs_dir / "r2"
    r2.mkdir(parents=True)
    assert km.tag_frequency_for_run(r2, kept_dir=empty.kept_dir) == ({}, None)
    assert "ss_tag_frequency" not in km.build_kohya_metadata(r2, r2 / "epoch1")
    assert not (r2 / km.SNAPSHOT_NAME).exists()


def test_description_only_sidecar_adds_no_tags(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    _png(d / "a.png")
    (d / "a.txt").write_text("\nA girl, smiling, in a park.")
    assert km.count_dir(d) == (1, {})


def test_nested_checkpoint_layout_and_rank_from_run(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    p.training.rank = 16
    p.save()
    _frame(p, "ep1__a", "1girl, solo")
    run = _stage_run(p)
    km.snapshot_tag_frequency(run)
    # diffusion-pipe nests epoch dirs under a timestamped sub-run dir.
    weights = run / "20261202_10-00-00" / "epoch3" / "adapter_model.safetensors"
    _tiny_safetensors(weights)
    p.training.rank = 64  # changed after the run
    p.save()
    assert training_lib.tag_run_safetensors(p, run)
    md = _meta(weights)
    assert md["ss_epoch"] == "3"
    assert md["ss_network_dim"] == "16"
    assert md["neme_anima_rank"] == "16"
    assert json.loads(md["ss_tag_frequency"]) == {"dataset": {"1girl": 1, "solo": 1}}


def test_moved_project_falls_back_to_kept_frames(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    _frame(p, "ep1__a", "1girl")
    run = _stage_run(p)
    (tmp_path / "p").rename(tmp_path / "moved")
    moved = Project.load(tmp_path / "moved")
    run = moved.training_runs_dir / run.name
    dirs, source = km.tag_frequency_for_run(run, kept_dir=moved.kept_dir)
    assert source == km.SOURCE_KEPT
    assert dirs["kept"]["tags"] == {"1girl": 1}


def test_tag_loras_backfills_old_run_and_reports(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    _frame(p, "ep1__a", "1girl, solo")
    run = _stage_run(p)
    weights = run / "epoch2" / "adapter_model.safetensors"
    _tiny_safetensors(weights)
    bare = p.training_runs_dir / "bare"
    _tiny_safetensors(bare / "epoch1" / "adapter_model.safetensors")
    (p.kept_dir / "ep1__a.txt").unlink()
    (p.kept_dir / "ep1__a.png").unlink()  # nothing left anywhere for "bare"

    r = CliRunner().invoke(app, ["project", "tag-loras", str(p.root)])
    assert r.exit_code == 0, r.output
    report = json.loads(r.stdout)
    assert report["runs_without_tags"] == ["bare", "run1"]
    md = _meta(weights)
    # Old run: staged symlinks now dangle (frame deleted) → no tags either,
    # but provenance + hyperparameters are still written.
    assert md["neme_anima_generated_by"] == "neme-anima"
    assert md["ss_network_dim"] == str(p.training.rank)


def test_provenance_includes_kohya_keys_after_snapshot(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    _frame(p, "ep1__a", "1girl, solo")
    run = _stage_run(p)
    km.snapshot_tag_frequency(run)
    weights = run / "epoch1" / "adapter_model.safetensors"
    _tiny_safetensors(weights)
    assert training_lib.tag_run_safetensors(p, run)
    md = _meta(weights)
    assert json.loads(md["ss_tag_frequency"]) == {"dataset": {"1girl": 1, "solo": 1}}
    assert md["neme_anima_project_slug"] == p.slug


# ---- trigger word ---------------------------------------------------------


def _trigger_project(tmp_path: Path, *, multi: bool = False) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    p.characters[0].trigger_token = "kanade"
    if multi:
        p.add_character(name="Sora", slug="sora")
        p.characters[1].trigger_token = "sora_tk"
    p.save()
    _frame(p, "ep1__a", "1girl, solo")
    if multi:
        _frame(p, "ep1__s", "1boy", slug="sora")
    return p


def test_run_start_snapshot_counts_trigger(tmp_path):
    p = _trigger_project(tmp_path)
    run = _stage_run(p)
    km.snapshot_tag_frequency(run)
    md = km.build_kohya_metadata(run, run / "epoch1", project=p)
    assert json.loads(md["ss_tag_frequency"]) == {
        "dataset": {"kanade": 1, "1girl": 1, "solo": 1},
    }


def test_kept_fallback_applies_trigger_and_core_tag_pruning(tmp_path):
    p = _trigger_project(tmp_path)
    p.characters[0].core_tags = ["solo"]
    p.characters[0].core_tags_enabled = True
    p.save()
    run = p.training_runs_dir / "old"
    run.mkdir(parents=True)  # nothing staged anymore
    dirs, source = km.tag_frequency_for_run(run, project=p)
    assert source == km.SOURCE_KEPT
    assert dirs["kept"]["tags"] == {"kanade": 1, "1girl": 1}


def test_moved_multi_character_run_remaps_staged_subdirs(tmp_path):
    p = _trigger_project(tmp_path, multi=True)
    run = _stage_run(p)
    (tmp_path / "p").rename(tmp_path / "moved")  # dataset.toml paths now dead
    moved = Project.load(tmp_path / "moved")
    run = moved.training_runs_dir / run.name
    dirs, source = km.tag_frequency_for_run(run, project=moved)
    # Staged images are absolute symlinks into the old path → dangle; the
    # kept fallback must still split per character and add each trigger.
    assert set(dirs) == {"default", "sora"}
    assert dirs["default"]["tags"]["kanade"] == 1
    assert dirs["sora"]["tags"] == {"sora_tk": 1, "1boy": 1}


def test_moved_multi_character_run_with_copied_files_uses_staged(tmp_path, monkeypatch):
    # Filesystems without symlinks get copies: the staged dir survives a move.
    import shutil
    monkeypatch.setattr(training_lib, "_link_or_copy", lambda s, d: shutil.copy2(s, d))
    p = _trigger_project(tmp_path, multi=True)
    run = _stage_run(p)
    (tmp_path / "p").rename(tmp_path / "moved")
    moved = Project.load(tmp_path / "moved")
    run = moved.training_runs_dir / run.name
    dirs, source = km.tag_frequency_for_run(run, project=moved)
    assert source == km.SOURCE_STAGED
    assert dirs["sora"]["tags"] == {"sora_tk": 1, "1boy": 1}


def test_old_backfill_snapshot_is_recomputed(tmp_path):
    p = _trigger_project(tmp_path)
    run = p.training_runs_dir / "old"
    run.mkdir(parents=True)
    # What the previous version froze: kept captions without the trigger.
    (run / km.SNAPSHOT_NAME).write_text(json.dumps({
        "version": 1, "source": km.SOURCE_KEPT,
        "dirs": {"kept": {"n_repeats": 1, "img_count": 1,
                          "tags": {"1girl": 1, "solo": 1}}},
    }))
    dirs, _ = km.tag_frequency_for_run(run, project=p)
    assert dirs["kept"]["tags"]["kanade"] == 1
    # A genuine run-start snapshot is never recomputed.
    (run / km.SNAPSHOT_NAME).write_text(json.dumps({
        "version": 1, "source": km.SOURCE_SNAPSHOT,
        "dirs": {"dataset": {"n_repeats": 1, "img_count": 1, "tags": {"x": 1}}},
    }))
    assert km.tag_frequency_for_run(run, project=p)[0]["dataset"]["tags"] == {"x": 1}


def test_provenance_trigger_comes_from_characters(tmp_path):
    p = _trigger_project(tmp_path, multi=True)
    run = _stage_run(p)
    km.snapshot_tag_frequency(run)
    weights = run / "epoch1" / "adapter_model.safetensors"
    _tiny_safetensors(weights)
    # Re-tagging overwrites keys written by an older version.
    training_lib.tag_safetensors_metadata(weights, {"ss_tag_frequency": "{}"})
    assert training_lib.tag_run_safetensors(p, run)
    md = _meta(weights)
    assert md["neme_anima_trigger_token"] == "kanade, sora_tk"
    assert json.loads(md["neme_anima_trigger_tokens"]) == {
        "default": "kanade", "sora": "sora_tk",
    }
    assert json.loads(md["ss_tag_frequency"])["sora"]["sora_tk"] == 1


def test_legacy_training_trigger_is_lifted_to_character(tmp_path):
    p = Project.create(tmp_path / "p", name="p")
    data = json.loads((p.root / "project.json").read_text())
    for c in data.get("characters", []):
        c["trigger_token"] = ""
        c.setdefault("training", {})["trigger_token"] = "oldtk"
    data.get("training", {}).pop("trigger_token", None)
    (p.root / "project.json").write_text(json.dumps(data))
    loaded = Project.load(p.root)
    assert loaded.characters[0].trigger_token == "oldtk"
    assert loaded.characters[0].training.trigger_token == ""
    # Clearing it in the UI must stick across a reload.
    loaded.characters[0].trigger_token = ""
    loaded.save()
    assert Project.load(p.root).characters[0].trigger_token == ""


def test_version1_staged_backfill_stays_frozen(tmp_path):
    p = _trigger_project(tmp_path)
    run = p.training_runs_dir / "old"
    run.mkdir(parents=True)
    frozen = {"dataset": {"n_repeats": 1, "img_count": 1, "tags": {"kanade": 1}}}
    (run / km.SNAPSHOT_NAME).write_text(json.dumps({
        "version": 1, "source": km.SOURCE_STAGED, "dirs": frozen,
    }))
    assert km.tag_frequency_for_run(run, project=p) == (frozen, km.SOURCE_STAGED)


def test_stale_backfill_kept_when_nothing_to_recompute(tmp_path):
    p = Project.create(tmp_path / "p", name="p")  # no frames left at all
    run = p.training_runs_dir / "old"
    run.mkdir(parents=True)
    stale = {"kept": {"n_repeats": 1, "img_count": 1, "tags": {"1girl": 1}}}
    (run / km.SNAPSHOT_NAME).write_text(json.dumps({
        "version": 1, "source": km.SOURCE_KEPT, "dirs": stale,
    }))
    assert km.tag_frequency_for_run(run, project=p) == (stale, km.SOURCE_KEPT)


def test_kept_fallback_leaves_out_unsorted_frames_of_multi_character_run(tmp_path):
    """A multi-character run trains one directory per character: frames
    owned by no current character aren't trained, so they aren't counted."""
    p = Project.create(tmp_path / "p", name="p")
    p.add_character(name="Mio")
    _frame(p, "ep1__a", "1girl", slug=p.characters[0].slug)
    _frame(p, "ep1__b", "1boy", slug="__unsorted__")
    run = p.training_runs_dir / "nodata"
    run.mkdir(parents=True)
    dirs, source = km.tag_frequency_for_run(run, kept_dir=p.kept_dir, project=p)
    assert source == km.SOURCE_KEPT
    assert set(dirs) == {p.characters[0].slug}
