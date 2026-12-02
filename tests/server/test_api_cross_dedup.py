"""Routes for the manual duplicates-across-videos scan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from neme_anima.dedup import preview_path
from neme_anima.server.app import create_app
from neme_anima.storage.project import Project


@pytest.fixture
def project(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    for name in ("ep01", "ep02"):
        v = tmp_path / f"{name}.mkv"
        v.write_bytes(b"")
        p.add_source(v)
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    for n in ("ep01__s0_t1_f10", "ep02__s0_t1_f10"):
        Image.new("RGB", (4, 4)).save(p.kept_dir / f"{n}.png")
    return p


@pytest.fixture
def app(tmp_path: Path, project: Project):
    a = create_app(state_dir=tmp_path / "state")
    a.state.registry.register(project)
    return a


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


def _stamp(p: Path) -> list[int]:
    st = p.stat()
    return [st.st_mtime_ns, st.st_size]


def _write_preview(project: Project) -> None:
    keeper, drop = "ep02__s0_t1_f10.png", "ep01__s0_t1_f10.png"
    preview_path(project).parent.mkdir(parents=True, exist_ok=True)
    preview_path(project).write_text(json.dumps({
        "version": 2, "created_at": "now", "threshold": 0.02, "inspected": 2,
        "drop_count": 1, "largest_group": 2,
        "groups": [{
            "character": "default", "keeper": keeper,
            "keeper_stamp": _stamp(project.kept_dir / keeper), "max_distance": 0.0,
            "drops": [{"name": drop, "distance": 0.0,
                       "stamp": _stamp(project.kept_dir / drop)}],
        }],
    }))


async def test_no_preview(client, project):
    r = await client.get(f"/api/projects/{project.slug}/dedup-across-videos")
    assert r.json() == {
        "preview": None, "still_kept": 0, "crops_lost": 0, "removal": "rejected",
        "active_job_id": None,
    }


async def test_removal_reports_where_frames_go(client, project):
    url = f"/api/projects/{project.slug}/dedup-across-videos"
    project.auto_delete_rejected = True
    project.save()
    assert (await client.get(url)).json()["removal"] == "rejected_auto_delete"
    project.thresholds_overrides = {"dedup": {"move_to_rejected": False}}
    project.save()
    assert (await client.get(url)).json()["removal"] == "deleted"


async def test_scan_queues_one_job(client, app, project):
    r = await client.post(f"/api/projects/{project.slug}/dedup-across-videos/scan")
    assert r.status_code == 202
    [job] = app.state.queue.snapshot()
    assert job.payload["kind"] == "dedup_all"
    again = await client.post(f"/api/projects/{project.slug}/dedup-across-videos/scan")
    assert again.status_code == 409
    got = (await client.get(f"/api/projects/{project.slug}/dedup-across-videos")).json()
    assert got["active_job_id"] == job.job_id


async def test_apply_moves_previewed_frames(client, project):
    _write_preview(project)
    got = (await client.get(f"/api/projects/{project.slug}/dedup-across-videos")).json()
    assert got["still_kept"] == 1 and got["preview"]["drop_count"] == 1
    r = await client.post(f"/api/projects/{project.slug}/dedup-across-videos/apply")
    assert r.json() == {"removed": 1, "skipped_groups": 0}
    assert not (project.kept_dir / "ep01__s0_t1_f10.png").exists()
    assert (project.rejected_dir / "ep01__s0_t1_f10.png").exists()
    assert not preview_path(project).exists()


async def test_apply_refused_while_a_job_is_queued(client, project):
    _write_preview(project)
    await client.post(f"/api/projects/{project.slug}/sources/extract-batch", json={})
    r = await client.post(f"/api/projects/{project.slug}/dedup-across-videos/apply")
    assert r.status_code == 409
    assert (project.kept_dir / "ep01__s0_t1_f10.png").exists()


async def test_apply_without_preview_is_404(client, project):
    r = await client.post(f"/api/projects/{project.slug}/dedup-across-videos/apply")
    assert r.status_code == 404


async def test_discard(client, project):
    _write_preview(project)
    r = await client.delete(f"/api/projects/{project.slug}/dedup-across-videos")
    assert r.status_code == 204 and not preview_path(project).exists()


async def test_reports_crops_that_removal_would_delete(client, project):
    _write_preview(project)
    Image.new("RGB", (2, 2)).save(project.kept_dir / "ep01__s0_t1_f10_crop.png")
    got = (await client.get(f"/api/projects/{project.slug}/dedup-across-videos")).json()
    assert got["still_kept"] == 1 and got["crops_lost"] == 1
