"""Projects from upstream neme-anima's ~/.neme-anima registry show up here."""

from __future__ import annotations

import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from neme_anima import locations
from neme_anima.server.app import create_app
from neme_anima.server.registry import ProjectRegistry
from neme_anima.storage.project import Project


def _upstream_project(name: str) -> Project:
    """A project created by the upstream app: listed in ~/.neme-anima."""
    home = locations._home()
    proj = Project.create(home / "neme-projects" / name, name=name)
    ProjectRegistry(home / ".neme-anima" / "db.sqlite").register(proj)
    return proj


def test_import_adds_missing_projects_and_leaves_the_source_alone(tmp_path):
    a = _upstream_project("alpha")
    src_db = locations._home() / ".neme-anima" / "db.sqlite"
    before = src_db.read_bytes()
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    assert reg.import_from(src_db) == 1
    assert [e.slug for e in reg.list()] == ["alpha"]
    assert Path(reg.get("alpha").folder) == a.root.resolve()
    assert src_db.read_bytes() == before
    # Idempotent.
    assert reg.import_from(src_db) == 0


def test_new_upstream_projects_are_picked_up_later(tmp_path):
    _upstream_project("alpha")
    src_db = locations._home() / ".neme-anima" / "db.sqlite"
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    reg.import_from(src_db)
    _upstream_project("beta")
    assert reg.import_from(src_db) == 1
    assert {e.slug for e in reg.list()} == {"alpha", "beta"}


def test_removed_project_is_not_imported_again(tmp_path):
    _upstream_project("alpha")
    src_db = locations._home() / ".neme-anima" / "db.sqlite"
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    reg.import_from(src_db)
    reg.unregister("alpha")
    assert reg.import_from(src_db) == 0
    assert reg.list() == []


def test_slug_taken_here_is_never_overwritten(tmp_path):
    _upstream_project("alpha")
    mine = Project.create(tmp_path / "mine" / "alpha", name="alpha")
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    reg.register(mine)
    assert reg.import_from(locations._home() / ".neme-anima" / "db.sqlite") == 0
    assert Path(reg.get("alpha").folder) == mine.root.resolve()


def test_folder_without_project_json_is_retried_later(tmp_path):
    a = _upstream_project("alpha")
    pj = a.root / "project.json"
    saved = pj.read_text()
    pj.unlink()
    src_db = locations._home() / ".neme-anima" / "db.sqlite"
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    assert reg.import_from(src_db) == 0
    pj.write_text(saved)
    assert reg.import_from(src_db) == 1


def test_missing_or_same_registry_is_a_no_op(tmp_path):
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    assert reg.import_from(tmp_path / "nope.sqlite") == 0
    assert reg.import_from(tmp_path / "db.sqlite") == 0


async def test_project_list_shows_upstream_projects(tmp_path):
    _upstream_project("alpha")
    app = create_app(state_dir=tmp_path / "state")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        body = (await c.get("/api/projects")).json()
        assert [p["slug"] for p in body] == ["alpha"]
        assert body[0]["missing"] is False
        _upstream_project("beta")  # made in the upstream app while this one runs
        body = (await c.get("/api/projects")).json()
    assert {p["slug"] for p in body} == {"alpha", "beta"}


async def test_unreadable_project_does_not_hide_the_list(tmp_path):
    a = _upstream_project("alpha")
    _upstream_project("beta")
    app = create_app(state_dir=tmp_path / "state")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        await c.get("/api/projects")
        (a.root / "project.json").write_text(json.dumps({"broken": True}))
        resp = await c.get("/api/projects")
    assert resp.status_code == 200
    by_slug = {p["slug"]: p for p in resp.json()}
    assert by_slug["alpha"]["missing"] is True
    assert by_slug["beta"]["missing"] is False


def test_folder_scan_finds_projects_no_registry_lists(tmp_path):
    """Upstream's list was moved away by an older version of this checkout:
    the projects are still found in ~/neme-projects."""
    a = _upstream_project("alpha")
    (locations._home() / ".neme-anima" / "db.sqlite").unlink()
    (locations._home() / "neme-projects" / "not-a-project").mkdir()
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    assert reg.import_from(locations._home() / ".neme-anima" / "db.sqlite") == 0
    assert reg.import_folders([locations._home() / "neme-projects", tmp_path / "nope"]) == 1
    e = reg.get("alpha")
    assert (e.name, Path(e.folder)) == ("alpha", a.root.resolve())
    assert reg.import_folders([locations._home() / "neme-projects"]) == 0


def test_removed_scanned_project_stays_removed(tmp_path):
    mine = Project.create(locations.projects_dir() / "mine", name="mine")
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    reg.register(mine)
    reg.unregister("mine")
    assert reg.import_folders([locations.projects_dir()]) == 0
    assert reg.list() == []


def test_broken_project_json_in_scan_is_skipped(tmp_path):
    root = locations._home() / "neme-projects"
    (root / "bad").mkdir(parents=True)
    (root / "bad" / "project.json").write_text("{not json")
    reg = ProjectRegistry(tmp_path / "db.sqlite")
    assert reg.import_folders([root]) == 0


async def test_import_failure_does_not_break_the_list(tmp_path, monkeypatch):
    app = create_app(state_dir=tmp_path / "state")

    def boom(*_a, **_k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(ProjectRegistry, "import_folders", boom)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.get("/api/projects")
    assert resp.status_code == 200
