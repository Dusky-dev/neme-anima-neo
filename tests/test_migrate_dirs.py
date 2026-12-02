"""``neme-anima migrate-dirs``: move the home-dir folders, rewrite references."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3

import pytest

from neme_anima import locations
from neme_anima.migrate_dirs import build_rewriter, plan_moves, run_migration
from neme_anima.server.registry import ProjectRegistry
from neme_anima.storage.project import Project


@pytest.fixture
def legacy(monkeypatch):
    """An old install: everything under the (fake) home directory."""
    monkeypatch.delenv("NEME_STATE_DIR", raising=False)
    monkeypatch.delenv("DIFFUSION_PIPE_DIR", raising=False)
    monkeypatch.delenv("MODELS_DIR", raising=False)
    repo, home = locations.repo_root(), locations._home()

    dp = home / "diffusion-pipe"
    (dp / ".venv" / "bin").mkdir(parents=True)
    (dp / "train.py").write_text("")
    (dp / ".venv" / "bin" / "deepspeed").write_text(
        f"#!{dp}/.venv/bin/python\nimport deepspeed\n")
    os.chmod(dp / ".venv" / "bin" / "deepspeed", 0o755)
    (dp / ".venv" / "bin" / "activate").write_text(f"VIRTUAL_ENV='{dp}/.venv'\n")
    models = home / ".cache" / "neme-anima" / "models"
    models.mkdir(parents=True)
    (models / "dit.safetensors").write_bytes(b"w")

    state = home / ".neme-anima"
    state.mkdir()
    # Build the old install with the state dir pinned, so nothing adopts it early.
    monkeypatch.setenv("NEME_STATE_DIR", str(state))
    (state / "training-defaults.json").write_text(json.dumps({
        "diffusion_pipe_dir": str(dp), "dit_path": str(models / "dit.safetensors"),
    }))
    proj = Project.create(home / "neme-projects" / "megumin", name="megumin")
    proj.training.diffusion_pipe_dir = "~/diffusion-pipe"  # typed with ~
    proj.save()
    # A run whose staged dataset links back into the project.
    proj.kept_dir.mkdir(parents=True, exist_ok=True)
    (proj.kept_dir / "a.png").write_bytes(b"png")
    run = home / "neme-projects" / "megumin" / "training" / "runs" / "r1"
    (run / "dataset").mkdir(parents=True)
    os.symlink(proj.kept_dir / "a.png", run / "dataset" / "a.png")
    (run / "dataset.toml").write_text(f'[[directory]]\npath = "{run}/dataset"\n')
    ProjectRegistry(state / "db.sqlite").register(proj)
    # Unrelated folder that shares a prefix must not be touched.
    (home / "neme-projects-old").mkdir()
    monkeypatch.delenv("NEME_STATE_DIR")
    return repo, home


def test_plan_reports_each_folder(legacy):
    repo, home = legacy
    moves = {m.label: m for m in plan_moves()}
    assert set(moves) == {"projects", "diffusion-pipe", "training weights"}
    assert (home / ".neme-anima" / "db.sqlite").is_file()  # never moved
    assert {moves[k].action for k in ("projects", "diffusion-pipe", "training weights")} == {"move"}
    assert moves["projects"].dest == repo / "projects"


def test_migration_moves_and_rewrites_everything(legacy):
    repo, home = legacy
    report = run_migration(plan_moves())
    assert not report.errors

    dp, models, projects = repo / "diffusion-pipe", repo / "models", repo / "projects"
    assert (dp / "train.py").exists() and not (home / "diffusion-pipe").exists()
    assert (models / "dit.safetensors").exists()
    assert not (home / ".cache" / "neme-anima").exists()  # emptied, removed
    assert (home / "neme-projects-old").exists()

    defaults = json.loads((repo / ".neme-anima" / "training-defaults.json").read_text())
    assert defaults == {"diffusion_pipe_dir": str(dp), "dit_path": str(models / "dit.safetensors")}
    # The upstream app's own state is left exactly as it was.
    old_defaults = json.loads((home / ".neme-anima" / "training-defaults.json").read_text())
    assert old_defaults["diffusion_pipe_dir"] == str(home / "diffusion-pipe")

    with sqlite3.connect(repo / ".neme-anima" / "db.sqlite") as conn:
        (folder,) = conn.execute("SELECT folder FROM projects").fetchone()
    assert folder == str((projects / "megumin").resolve())
    proj = Project.load(projects / "megumin")
    assert proj.training.diffusion_pipe_dir == str(dp)

    run = projects / "megumin" / "training" / "runs" / "r1"
    assert os.readlink(run / "dataset" / "a.png") == str(proj.kept_dir / "a.png")
    assert (run / "dataset" / "a.png").read_bytes() == b"png"
    assert f'path = "{run}/dataset"' in (run / "dataset.toml").read_text()

    script = dp / ".venv" / "bin" / "deepspeed"
    assert script.read_text().startswith(f"#!{dp}/.venv/bin/python\n")
    assert os.access(script, os.X_OK)
    assert (dp / ".venv" / "bin" / "activate").read_text() == f"VIRTUAL_ENV='{dp}/.venv'\n"


def test_existing_destination_is_never_overwritten(legacy):
    repo, home = legacy
    (repo / "models").mkdir()
    (repo / "models" / "other.safetensors").write_bytes(b"keep")
    moves = {m.label: m for m in plan_moves()}
    assert moves["training weights"].action == "blocked"
    run_migration(list(moves.values()))
    assert (home / ".cache" / "neme-anima" / "models" / "dit.safetensors").exists()
    assert (repo / "models" / "other.safetensors").read_bytes() == b"keep"
    # The defaults still point at the weights where they really are.
    defaults = json.loads((repo / ".neme-anima" / "training-defaults.json").read_text())
    old_models = home / ".cache" / "neme-anima" / "models"
    assert defaults["dit_path"] == str(old_models / "dit.safetensors")


def test_empty_destination_dir_is_replaced(legacy):
    repo, _home = legacy
    (repo / "projects").mkdir()
    moves = {m.label: m for m in plan_moves()}
    assert moves["projects"].action == "move"
    run_migration(list(moves.values()))
    assert (repo / "projects" / "megumin" / "project.json").exists()


def test_rewriter_matches_whole_path_components_only(tmp_path):
    old, new = tmp_path / "home" / "neme-projects", tmp_path / "repo" / "projects"
    rw = build_rewriter({old: new})
    assert rw(f'"{old}/a"') == f'"{new}/a"'
    assert rw(f"{old}") == f"{new}"
    assert rw(f'"{old}-old/a"') == f'"{old}-old/a"'
    assert rw(f'"/mnt{old}/a"') == f'"/mnt{old}/a"'


def test_symlinked_legacy_folder_is_left_alone(legacy, tmp_path):
    _repo, home = legacy
    elsewhere = tmp_path / "bigdisk" / "models"
    elsewhere.mkdir(parents=True)
    (elsewhere / "w.safetensors").write_bytes(b"w")
    link = home / ".cache" / "neme-anima" / "models"
    shutil.rmtree(link)
    os.symlink(elsewhere, link)
    moves = {m.label: m for m in plan_moves()}
    assert moves["training weights"].action == "symlink"
    run_migration(list(moves.values()))
    assert link.is_symlink() and (elsewhere / "w.safetensors").exists()


def test_warns_while_upstream_still_uses_the_home_folders(legacy):
    _repo, home = legacy
    from neme_anima.migrate_dirs import upstream_still_installed
    assert upstream_still_installed() == home / ".neme-anima"
    shutil.rmtree(home / ".neme-anima")
    assert upstream_still_installed() is None


def test_migration_keeps_projects_only_found_on_disk(legacy):
    """A project no registry lists (its list was moved away by an older
    version) is still found in ~/neme-projects and follows the move."""
    repo, home = legacy
    (home / ".neme-anima" / "db.sqlite").unlink()
    run_migration(plan_moves())
    with sqlite3.connect(repo / ".neme-anima" / "db.sqlite") as conn:
        rows = conn.execute("SELECT slug, folder FROM projects").fetchall()
    assert rows == [("megumin", str((repo / "projects" / "megumin").resolve()))]
