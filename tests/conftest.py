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
