"""Images and captions put into kept/ outside the UI show in the Frames tab,
and the Frames tab agrees with what training would use."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from neme_anima.server.app import create_app
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project


def _drop_files(p: Project) -> None:
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 30)).save(p.kept_dir / "a.png")
    (p.kept_dir / "a.txt").write_text("1girl, solo\n")
    Image.new("RGB", (40, 30)).save(p.kept_dir / "b.jpg")
    (p.kept_dir / "b.txt").write_text("1girl, smile\n")
    Image.new("RGB", (40, 30)).save(p.kept_dir / "c.png")  # no caption
    # Moved back by hand from rejected/: its last record says rejected.
    Image.new("RGB", (40, 30)).save(p.kept_dir / "ep01__s000_t000_f000001.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename="ep01__s000_t000_f000001", kept=False, scene_idx=0, tracklet_id=0,
        frame_idx=1, timestamp_seconds=0.0, bbox=(0, 0, 1, 1), ccip_distance=0.3,
        sharpness=0, visibility=0, aspect=1, score=0, video_stem="ep01",
        character_slug=p.characters[0].slug,
    ))
    # Copied in a while ago: adoption waits out files still being written.
    old = time.time() - 3600
    for f in p.kept_dir.iterdir():
        os.utime(f, (old, old))


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project.create(tmp_path / "p", name="p")


@pytest.fixture
async def client(tmp_path: Path, project: Project):
    app = create_app(state_dir=tmp_path / "state")
    app.state.registry.register(project)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def _frames(client, slug: str, **params) -> dict:
    resp = await client.get(f"/api/projects/{slug}/frames", params=params)
    assert resp.status_code == 200
    return resp.json()


async def _preview_total(client, slug: str, character: str | None = None) -> int:
    url = f"/api/projects/{slug}/training/dataset-preview"
    resp = await client.get(url, params={"character": character} if character else {})
    assert resp.status_code == 200
    return resp.json()["total_images"]


async def test_untracked_files_show_in_frames_tab(client, project: Project):
    _drop_files(project)
    body = await _frames(client, project.slug)
    names = sorted(i["filename"] for i in body["items"])
    assert names == ["a", "b", "c", "ep01__s000_t000_f000001"]
    by = {i["filename"]: i for i in body["items"]}
    assert by["a"]["has_tags"] and by["b"]["has_tags"] and not by["c"]["has_tags"]
    assert (await client.get(f"/api/projects/{project.slug}/frames/b/image")).status_code == 200
    assert len(body["items"]) == await _preview_total(client, project.slug)


async def test_frames_and_dataset_agree_in_multi_character_project(client, project: Project):
    project.add_character(name="Mio")
    _drop_files(project)
    body = await _frames(client, project.slug)
    assert body["unsorted_total"] == 4
    unsorted = await _frames(client, project.slug, character_slug="__unsorted__")
    assert len(unsorted["items"]) == 4
    # Unsorted frames aren't trained in a multi-character run: the summary
    # reports them apart instead of counting them.
    preview = (await client.get(
        f"/api/projects/{project.slug}/training/dataset-preview")).json()
    assert (preview["total_images"], preview["unsorted_images"]) == (0, 4)
    assert len(body["items"]) == preview["total_images"] + preview["unsorted_images"]
    # Per character: nothing belongs to Mio until the user moves it there.
    mio = await _frames(client, project.slug, character_slug="mio")
    assert len(mio["items"]) == 0 == await _preview_total(client, project.slug, "mio")


async def test_adopted_frame_can_be_moved_tagged_and_deleted(client, project: Project):
    project.add_character(name="Mio")
    _drop_files(project)
    await _frames(client, project.slug)
    base = f"/api/projects/{project.slug}/frames"
    moved = await client.post(f"{base}/a/character", json={"character_slug": "mio"})
    assert moved.status_code == 200
    mio = await _frames(client, project.slug, character_slug="mio")
    assert [i["filename"] for i in mio["items"]] == ["a"]
    assert await _preview_total(client, project.slug, "mio") == 1
    resp = await client.put(f"{base}/c/tags", json={"text": "1girl, added in ui"})
    assert resp.status_code == 200
    assert "added in ui" in (project.kept_dir / "c.txt").read_text()
    assert (await client.delete(f"{base}/b")).status_code == 204
    assert not (project.kept_dir / "b.png").exists()
