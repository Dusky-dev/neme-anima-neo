"""GET/POST /frames/trigger-check: trigger words left among caption tags."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from neme_anima.server.app import create_app
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project


@pytest.fixture
def project(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "p", name="Yui")
    p.characters[0].trigger_token = "yui_hirasawa"
    p.add_character(name="Mio").trigger_token = "1girl, akiyama mio"
    p.add_character(name="Ritsu")  # no trigger
    p.save()
    return p


@pytest.fixture
async def client(tmp_path: Path, project: Project):
    app = create_app(state_dir=tmp_path / "state")
    app.state.registry.register(project)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test",
    ) as c:
        yield c


def _seed(project: Project, name: str, caption: str, slug: str = "default") -> None:
    Image.new("RGB", (16, 16)).save(project.kept_dir / f"{name}.png")
    (project.kept_dir / f"{name}.txt").write_text(caption, encoding="utf-8")
    MetadataLog(project.metadata_path).append(FrameRecord(
        filename=name, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 16, 16), ccip_distance=0.05,
        sharpness=1.0, visibility=1.0, aspect=1.0, score=0.9,
        video_stem="ep01", character_slug=slug,
    ))


def _caption(project: Project, name: str) -> str:
    return (project.kept_dir / f"{name}.txt").read_text(encoding="utf-8")


URL = "/api/projects/p/frames/trigger-check"


async def _check(client) -> dict:
    r = await client.get(URL)
    assert r.status_code == 200
    return r.json()


async def _apply(client, **body) -> dict:
    r = await client.post(URL, json=body)
    assert r.status_code == 200
    return r.json()


async def test_finds_own_and_other_triggers_without_changing_anything(client, project):
    _seed(project, "own", "Yui Hirasawa, smile\nyui_hirasawa waves\n")
    _seed(project, "other", "1girl, akiyama_mio, smile\n")
    _seed(project, "clean", "1girl, akiyama mio (cosplay)\nakiyama mio\n")
    body = await _check(client)
    assert body == {
        "checked": 3,
        "own": [{"filename": "own", "owner_slug": "default"}],
        "others": [{"filename": "other", "owner_slug": "default", "character_slug": "mio"}],
    }
    assert _caption(project, "own") == "Yui Hirasawa, smile\nyui_hirasawa waves\n"


async def test_removes_own_trigger_and_keeps_generic_tags_and_description(client, project):
    _seed(project, "a", "1girl, akiyama mio, smile\nakiyama mio waves\n", "mio")
    assert (await _apply(client, own=["a"]))["untagged"] == ["a"]
    assert _caption(project, "a") == "1girl, smile\nakiyama mio waves\n"


async def test_remove_only(client, project):
    _seed(project, "a", "akiyama mio, smile\n")
    r = await _apply(client, others=[
        {"filename": "a", "character_slug": "mio", "remove_tag": True},
    ])
    assert (r["copied"], _caption(project, "a")) == ([], "smile\n")


async def test_add_only_keeps_tag_and_is_not_asked_or_copied_again(client, project):
    _seed(project, "a", "yui_hirasawa, akiyama mio, smile\n")
    decision = {"filename": "a", "character_slug": "mio", "add_to_character": True}
    [copy] = (await _apply(client, own=["a"], others=[decision]))["copied"]
    assert _caption(project, "a") == "akiyama mio, smile\n"
    assert _caption(project, copy) == "smile\n"
    items = (await client.get("/api/projects/p/frames?character_slug=mio")).json()["items"]
    assert [i["filename"] for i in items] == [copy]
    again = await _check(client)
    assert (again["own"], again["others"]) == ([], [])
    r = await _apply(client, others=[decision])
    assert (r["copied"], r["skipped"]) == ([], 1)


async def test_remove_and_add(client, project):
    _seed(project, "a", "akiyama mio, smile\n")
    r = await _apply(client, others=[{
        "filename": "a", "character_slug": "mio",
        "remove_tag": True, "add_to_character": True,
    }])
    assert len(r["copied"]) == 1
    assert _caption(project, "a") == "smile\n"
    assert _caption(project, r["copied"][0]) == "smile\n"


async def test_unsorted_frame_moves_instead_of_leaving_a_twin(client, project):
    _seed(project, "a", "akiyama mio, smile\n", "gone")
    r = await _apply(client, others=[
        {"filename": "a", "character_slug": "mio", "add_to_character": True},
    ])
    assert (r["moved"], r["copied"]) == (["a"], [])
    assert _caption(project, "a") == "smile\n"
    assert len(list(project.kept_dir.glob("*.png"))) == 1


async def test_shared_trigger_belongs_to_the_owner(client, project):
    project.characters[2].trigger_token = "yui_hirasawa"
    project.save()
    _seed(project, "a", "yui_hirasawa, smile\n")
    body = await _check(client)
    assert len(body["own"]) == 1
    assert body["others"] == []


async def test_generic_only_trigger_never_matches(client, project):
    project.characters[2].trigger_token = "1girl, solo"
    project.save()
    _seed(project, "a", "1girl, solo\n", "ritsu")
    body = await _check(client)
    assert (body["own"], body["others"]) == ([], [])
