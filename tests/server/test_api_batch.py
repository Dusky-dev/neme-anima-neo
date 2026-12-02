"""Tests for the batch-extraction routes (extract-batch, resume, batch state).

The ASGI test transport doesn't run the app lifespan, so the queue worker
never starts: submitted jobs stay ``pending``, which is exactly the state the
"already queued" guards need to see.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from neme_anima.pipeline_batch import new_batch_state, save_batch_state
from neme_anima.server.app import create_app
from neme_anima.storage.project import Project


@pytest.fixture
def project(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    for name in ("ep01", "ep02"):
        v = tmp_path / f"{name}.mkv"
        v.write_bytes(b"")
        p.add_source(v)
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


async def test_batch_state_empty(client, project):
    r = await client.get(f"/api/projects/{project.slug}/batch")
    assert r.status_code == 200
    assert r.json() == {"state": None, "active_job_id": None, "resumable": False}


async def test_extract_batch_enqueues_one_job(client, app, project):
    r = await client.post(
        f"/api/projects/{project.slug}/sources/extract-batch",
        json={"source_indices": [1, 0]},
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    [job] = app.state.queue.snapshot()
    assert job.job_id == job_id
    assert job.payload["kind"] == "extract_batch"
    assert job.payload["source_indices"] == [1, 0]
    assert job.payload["resume"] is False
    assert job.payload["consented_wipe"] == {"ep01": 0, "ep02": 0}

    # A second batch for the same project is refused while one is queued.
    r2 = await client.post(f"/api/projects/{project.slug}/sources/extract-batch", json={})
    assert r2.status_code == 409
    state = (await client.get(f"/api/projects/{project.slug}/batch")).json()
    assert state["active_job_id"] == job_id


async def test_extract_batch_defaults_to_all_sources(client, app, project):
    r = await client.post(f"/api/projects/{project.slug}/sources/extract-batch", json={})
    assert r.status_code == 202
    assert app.state.queue.snapshot()[0].payload["source_indices"] == [0, 1]


async def test_extract_batch_validates_indices(client, project):
    r = await client.post(
        f"/api/projects/{project.slug}/sources/extract-batch",
        json={"source_indices": [5]},
    )
    assert r.status_code == 404
    r = await client.post(
        f"/api/projects/{project.slug}/sources/extract-batch",
        json={"source_indices": []},
    )
    assert r.status_code == 400


async def test_resume_requires_unfinished_batch(client, project):
    r = await client.post(f"/api/projects/{project.slug}/sources/extract-batch/resume")
    assert r.status_code == 409

    st = new_batch_state(project, [0, 1])
    st.phase = "done"
    save_batch_state(project, st)
    r = await client.post(f"/api/projects/{project.slug}/sources/extract-batch/resume")
    assert r.status_code == 409


async def test_interrupted_batch_is_resumable(client, app, project):
    st = new_batch_state(project, [0, 1])
    st.phase = "identify"
    st.videos["ep01"].scan = "done"
    save_batch_state(project, st)

    body = (await client.get(f"/api/projects/{project.slug}/batch")).json()
    assert body["resumable"] is True
    assert body["state"]["phase"] == "identify"
    assert body["state"]["counts"]["scan"] == 1

    r = await client.post(f"/api/projects/{project.slug}/sources/extract-batch/resume")
    assert r.status_code == 202
    assert app.state.queue.snapshot()[0].payload["resume"] is True
    body = (await client.get(f"/api/projects/{project.slug}/batch")).json()
    assert body["resumable"] is False  # now queued


async def test_runner_dispatches_batch_with_cancel_token(project, monkeypatch):
    import asyncio

    from neme_anima.server.app import _make_pipeline_runner
    from neme_anima.server.events import Broadcaster

    seen: dict = {}

    def fake_batch(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr("neme_anima.pipeline_batch.run_extract_batch", fake_batch)
    runner = _make_pipeline_runner({})
    cancel = asyncio.Event()
    await runner(
        "job1",
        {
            "kind": "extract_batch",
            "project_folder": str(project.root.resolve()),
            "project_slug": project.slug,
            "source_indices": [1],
            "resume": False,
        },
        Broadcaster(),
        cancel,
    )
    assert seen["source_indices"] == [1]
    assert seen["resume"] is False
    assert seen["consented_wipe"] is None
    assert seen["should_stop"]() is False
    cancel.set()
    assert seen["should_stop"]() is True


async def test_discard_batch(client, project):
    save_batch_state(project, new_batch_state(project, [0]))
    r = await client.delete(f"/api/projects/{project.slug}/batch")
    assert r.status_code == 204
    body = (await client.get(f"/api/projects/{project.slug}/batch")).json()
    assert body["state"] is None
    # Refused while a batch is queued.
    await client.post(f"/api/projects/{project.slug}/sources/extract-batch", json={})
    r = await client.delete(f"/api/projects/{project.slug}/batch")
    assert r.status_code == 409
