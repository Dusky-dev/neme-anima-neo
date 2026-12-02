"""Suite-wide fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_state_dir(tmp_path_factory, monkeypatch):
    """Point ``$NEME_STATE_DIR`` at a fresh temp dir for every test.

    ``Project.create`` seeds new projects from the global defaults file in
    the state dir, so without this a developer's real ``~/.neme-anima``
    would leak into the suite. Tests that need a specific state dir still
    ``monkeypatch.setenv`` it themselves.
    """
    monkeypatch.setenv("NEME_STATE_DIR", str(tmp_path_factory.mktemp("state")))


@pytest.fixture(autouse=True)
def _isolated_locations(tmp_path_factory, monkeypatch):
    """Keep :mod:`neme_anima.locations` away from the real checkout and home.

    Without this, a test that clears ``$NEME_STATE_DIR`` would resolve the
    state dir inside this checkout and could move a developer's real
    ``~/.neme-anima`` into it.
    """
    from neme_anima import locations

    base = tmp_path_factory.mktemp("loc")
    (base / "repo").mkdir()
    (base / "home").mkdir()
    monkeypatch.setattr(locations, "repo_root", lambda: base / "repo")
    monkeypatch.setattr(locations, "_home", lambda: base / "home")
