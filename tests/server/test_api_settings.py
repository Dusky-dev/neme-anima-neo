"""Tests for /api/settings/global."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from neme_anima import global_settings as gs
from neme_anima.server.app import create_app


@pytest.fixture
async def client(tmp_path: Path):
    a = create_app(state_dir=tmp_path / "state")
    async with AsyncClient(transport=ASGITransport(app=a), base_url="http://test") as c:
        yield c


async def test_get_defaults(client):
    body = (await client.get("/api/settings/global")).json()
    assert body["settings"] == {
        "paths": {}, "training": {}, "presets": {}, "thresholds": {}, "project": {},
    }
    assert body["builtin"]["training"]["rank"] == 32
    assert body["builtin"]["presets"]["character"]["epochs"] == 60
    assert "epochs" not in body["builtin"]["training"]  # per preset only
    assert body["path"] == str(gs.settings_path())


async def test_put_then_new_project_is_seeded(client, tmp_path):
    put = {
        "paths": {"dit_path": "/m/dit"},
        "training": {"rank": 8},
        "presets": {"style": {"learning_rate": 1.0}, "character": {"epochs": 99}},
        "thresholds": {"detect": {"frame_stride": 3}},
        "project": {"pause_before_tag": False, "llm": {"model": "qwen"}},
    }
    r = await client.put("/api/settings/global", json=put)
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["training"] == {"rank": 8}
    assert r.json()["settings"]["presets"] == {
        "style": {"learning_rate": 1.0}, "character": {"epochs": 99},
    }

    r = await client.post("/api/projects", json={"name": "N", "folder": str(tmp_path / "n")})
    assert r.status_code == 201, r.text
    view = r.json()
    assert view["thresholds_overrides"] == {"detect": {"frame_stride": 3}}
    assert view["pause_before_tag"] is False
    assert view["llm"]["model"] == "qwen"
    cfg = (await client.get(f"/api/projects/{view['slug']}/training/config")).json()["config"]
    assert cfg["rank"] == 8 and cfg["dit_path"] == "/m/dit"
    # New projects start on the style preset: its default, not character's.
    assert cfg["preset"] == "style"
    assert cfg["learning_rate"] == 1.0 and cfg["epochs"] == 40


@pytest.mark.parametrize("bad", [
    {"training": {"rank": True}},
    {"training": {"rank": "8"}},
    {"training": {"trigger_token": "me"}},
    {"training": {"dit_path": "/x"}},
    {"training": {"nope": 1}},
    {"training": {"preset": "character"}},
    {"training": {"caption_mode": "mixd"}},
    {"training": {"epochs": 30}},                   # per preset only
    {"presets": {"anime": {"epochs": 30}}},
    {"presets": {"style": {"rank": 8}}},
    {"presets": {"style": {"epochs": "30"}}},
    {"thresholds": {"detect": {"track_buffer": 1}}},
    {"thresholds": {"detect": {"frame_stride": 1.5}}},
    {"thresholds": {"bogus": {}}},
    {"project": {"llm": {"api_key": "s"}}},
    {"project": {"pause_before_tag": 1}},
    {"paths": {"dit_path": 3}},
    {"other": {}},
])
async def test_put_rejects_bad_payloads(client, bad):
    r = await client.put("/api/settings/global", json=bad)
    assert r.status_code == 422, (bad, r.text)
    assert not gs.settings_path().exists()


async def test_delete_resets_but_keeps_paths(client):
    await client.put("/api/settings/global", json={
        "paths": {"vae_path": "/v"}, "training": {"rank": 8},
    })
    body = (await client.delete("/api/settings/global")).json()
    assert body["settings"] == {
        "paths": {"vae_path": "/v"}, "training": {}, "presets": {},
        "thresholds": {}, "project": {},
    }


async def test_get_reports_corrupt_file_and_save_moves_it_aside(client):
    gs.settings_path().parent.mkdir(parents=True, exist_ok=True)
    gs.settings_path().write_text("{oops")
    body = (await client.get("/api/settings/global")).json()
    assert "not valid JSON" in body["file_problem"]
    assert body["choices"]["caption_mode"] == ["tags", "nl", "mixed"]
    r = await client.put("/api/settings/global", json={"training": {"rank": 4}})
    assert r.status_code == 200 and r.json()["file_problem"] is None
    assert gs.settings_path().with_name("training-defaults.json.bad").read_text() == "{oops"
