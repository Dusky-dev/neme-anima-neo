"""Default folders live in the checkout; an old ~/.neme-anima is copied from, never moved."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from neme_anima import locations


@pytest.fixture
def fake(monkeypatch):
    """(repo, home) from the autouse fixture, with $NEME_STATE_DIR cleared."""
    monkeypatch.delenv("NEME_STATE_DIR", raising=False)
    monkeypatch.delenv("DIFFUSION_PIPE_DIR", raising=False)
    monkeypatch.delenv("MODELS_DIR", raising=False)
    return locations.repo_root(), locations._home()


def test_real_checkout_is_detected():
    # This test file sits in the checkout, two levels below its root.
    root = Path(__file__).resolve().parents[1]
    assert locations._checkout_at(root) == root
    assert locations._checkout_at(root / "tests") is None


def test_defaults_are_inside_the_checkout(fake):
    repo, _home = fake
    assert locations.state_dir() == repo / ".neme-anima"
    assert locations.projects_dir() == repo / "projects"
    assert locations.diffusion_pipe_dir() == repo / "diffusion-pipe"
    assert locations.models_dir() == repo / "models"


def test_env_overrides_win(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_STATE_DIR", str(tmp_path / "s"))
    monkeypatch.setenv("DIFFUSION_PIPE_DIR", str(tmp_path / "dp"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "m"))
    assert locations.state_dir() == tmp_path / "s"
    assert locations.diffusion_pipe_dir() == tmp_path / "dp"
    assert locations.models_dir() == tmp_path / "m"


def test_installed_package_falls_back_to_home(fake, monkeypatch):
    _repo, home = fake
    monkeypatch.setattr(locations, "repo_root", lambda: None)
    assert locations.state_dir() == home / ".neme-anima"
    assert locations.projects_dir() == home / "neme-projects"
    assert locations.diffusion_pipe_dir() == home / "diffusion-pipe"
    assert locations.models_dir() == home / ".cache" / "neme-anima" / "models"


def test_legacy_state_dir_seeds_the_checkout_and_is_left_alone(fake):
    repo, home = fake
    legacy = home / ".neme-anima"
    legacy.mkdir()
    (legacy / "db.sqlite").write_bytes(b"registry")
    (legacy / "training-defaults.json").write_text("{}")
    (legacy / "danbooru-tags.csv").write_text("tag,0,1\n")
    assert locations.state_dir() == repo / ".neme-anima"
    # Settings and tag list are copied; the registry is imported per listing.
    assert (repo / ".neme-anima" / "training-defaults.json").read_text() == "{}"
    assert (repo / ".neme-anima" / "danbooru-tags.csv").exists()
    assert not (repo / ".neme-anima" / "db.sqlite").exists()
    # The upstream app's folder is untouched.
    assert sorted(p.name for p in legacy.iterdir()) == [
        "danbooru-tags.csv", "db.sqlite", "training-defaults.json"]


def test_existing_checkout_state_dir_is_not_reseeded(fake):
    repo, home = fake
    (repo / ".neme-anima").mkdir()
    (home / ".neme-anima").mkdir()
    (home / ".neme-anima" / "training-defaults.json").write_text("{}")
    assert locations.state_dir() == repo / ".neme-anima"
    assert not (repo / ".neme-anima" / "training-defaults.json").exists()
    assert (home / ".neme-anima").exists()


def test_failed_seed_still_uses_the_checkout(fake, monkeypatch):
    repo, home = fake
    (home / ".neme-anima").mkdir()
    (home / ".neme-anima" / "training-defaults.json").write_text("{}")

    def boom(*_a, **_k):
        raise PermissionError("nope")

    monkeypatch.setattr(locations.shutil, "copy2", boom)
    assert locations.state_dir() == repo / ".neme-anima"
    assert (home / ".neme-anima" / "training-defaults.json").exists()


def test_move_dir_across_filesystems_copies_then_removes(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "f.txt").write_text("x")
    os.symlink("sub/f.txt", src / "link")
    real_rename = os.rename

    def rename(a, b):
        if Path(a) == src:
            raise OSError(errno.EXDEV, "cross-device")
        return real_rename(a, b)

    monkeypatch.setattr(locations.os, "rename", rename)
    dest = tmp_path / "other" / "dest"
    locations.move_dir(src, dest)
    assert (dest / "sub" / "f.txt").read_text() == "x"
    assert os.readlink(dest / "link") == "sub/f.txt"
    assert not src.exists()
    assert not (tmp_path / "other" / "dest.moving").exists()


def test_move_dir_failed_copy_leaves_no_partial_dest(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()

    def rename(_a, _b):
        raise OSError(errno.EXDEV, "cross-device")

    def copytree(*_a, **_k):
        (tmp_path / "dest.moving").mkdir()
        raise OSError("disk full")

    monkeypatch.setattr(locations.os, "rename", rename)
    monkeypatch.setattr(locations.shutil, "copytree", copytree)
    with pytest.raises(OSError):
        locations.move_dir(src, tmp_path / "dest")
    assert src.exists()
    assert not (tmp_path / "dest").exists()
    assert not (tmp_path / "dest.moving").exists()


def test_move_dir_refuses_existing_dest(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        locations.move_dir(tmp_path / "a", tmp_path / "b")
