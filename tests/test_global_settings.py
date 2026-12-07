"""Global defaults for new projects (``neme_anima.global_settings``)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from neme_anima import global_settings as gs
from neme_anima.cli import app
from neme_anima.storage.project import Project

FULL = {
    "diffusion_pipe_dir": "/opt/dp",
    "dit_path": "/m/dit.safetensors",
    "training": {"rank": 16, "epochs": 30, "learning_rate": 1e-4,
                 "resolutions": [512], "sample_prompts": ["a cat"]},
    "thresholds": {"detect": {"frame_stride": 2, "detect_faces": True},
                   "tag": {"exclude_tags": ["blurry"], "general_threshold": 0.5}},
    "project": {"pause_before_tag": False, "auto_delete_rejected": True,
                "llm": {"enabled": True, "endpoint": "http://llm:1",
                        "model": "m", "disable_thinking": True}},
}


def _write(data: dict) -> None:
    gs.settings_path().parent.mkdir(parents=True, exist_ok=True)
    gs.settings_path().write_text(json.dumps(data))


def test_state_dir_honours_env(tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_STATE_DIR", str(tmp_path / "sd"))
    assert gs.settings_path() == tmp_path / "sd" / "training-defaults.json"
    monkeypatch.delenv("NEME_STATE_DIR")
    from neme_anima import locations

    assert gs.settings_path() == locations.repo_root() / ".neme-anima" / "training-defaults.json"


def test_sanitize_is_lenient_and_drops_bad_entries():
    clean = gs.sanitize({
        "dit_path": 5,                                      # wrong type
        "training": {"rank": True, "epochs": "3",           # bool / str for int
                     "trigger_token": "me", "dit_path": "/x",  # denied
                     "learning_rate": 1, "bogus": 1},       # int ok for float
        "thresholds": {"detect": {"frame_stride": 2, "track_buffer": 9},  # not exposed
                       "nope": {"x": 1}, "crop": "bad"},
        "project": {"pause_before_tag": "yes", "tag_autocomplete": False,
                    "llm": {"api_key": "secret", "model": "m"}},
    })
    assert clean["paths"] == {}
    assert clean["training"] == {}
    # A legacy flat preset key counts for both presets.
    assert clean["presets"] == {
        "style": {"learning_rate": 1.0}, "character": {"learning_rate": 1.0},
    }
    assert clean["thresholds"] == {"detect": {"frame_stride": 2}}
    assert clean["project"] == {"tag_autocomplete": False, "llm": {"model": "m"}}


def test_corrupt_file_never_breaks_project_create(tmp_path):
    gs.settings_path().parent.mkdir(parents=True, exist_ok=True)
    gs.settings_path().write_text("{not json")
    p = Project.create(tmp_path / "p", name="p")
    assert p.thresholds_overrides == {}


def test_new_project_is_seeded(tmp_path):
    _write(FULL)
    p = Project.load(Project.create(tmp_path / "p", name="p").root)
    t = p.training
    assert (t.rank, t.epochs, t.learning_rate) == (16, 30, 1e-4)
    assert t.resolutions == [512] and t.sample_prompts == ["a cat"]
    assert t.diffusion_pipe_dir == "/opt/dp" and t.dit_path == "/m/dit.safetensors"
    assert t.trigger_token == ""
    assert p.thresholds_overrides == FULL["thresholds"]
    assert p.pause_before_tag is False and p.auto_delete_rejected is True
    assert p.tag_autocomplete is True  # not set globally → built-in
    assert (p.llm.enabled, p.llm.endpoint, p.llm.model) == (True, "http://llm:1", "m")
    assert p.llm.disable_thinking is True  # survives a reload now
    assert p.llm.api_key == ""


def test_later_global_changes_never_reach_existing_projects(tmp_path):
    _write(FULL)
    root = Project.create(tmp_path / "p", name="p").root
    before = (root / "project.json").read_bytes()
    gs.save({"training": {"rank": 64}, "thresholds": {"detect": {"frame_stride": 8}},
             "project": {"pause_before_tag": True}})
    p = Project.load(root)
    assert p.training.rank == 16
    assert p.thresholds_overrides["detect"]["frame_stride"] == 2
    p.save()
    assert (root / "project.json").read_bytes() == before


# Everything except the installer paths: an EMPTY trainer path is still
# filled from the file on load (pre-existing TrainingConfig.__post_init__
# behaviour, deliberately kept), so the paths are left out of the
# "existing projects are untouched" round-trips below.
SECTIONS_ONLY = {k: v for k, v in FULL.items() if k not in gs.PATH_KEYS}


def _roundtrip(root: Path) -> bytes:
    Project.load(root).save()
    return (root / "project.json").read_bytes()


def test_load_save_of_existing_project_ignores_globals(tmp_path):
    root = Project.create(tmp_path / "p", name="p").root
    baseline = _roundtrip(root)
    _write(SECTIONS_ONLY)
    assert _roundtrip(root) == baseline


def test_load_save_of_legacy_project_ignores_globals(tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    legacy = {
        "name": "old", "slug": "legacy", "created_at": "2025-01-01T00:00:00+00:00",
        "refs": [], "sources": [],
        "training": {"rank": 8, "epochs": 5, "diffusion_pipe_dir": "/mine"},
    }
    (root / "project.json").write_text(json.dumps(legacy))
    baseline = _roundtrip(root)
    (root / "project.json").write_text(json.dumps(legacy))
    _write(SECTIONS_ONLY)
    assert _roundtrip(root) == baseline
    assert Project.load(root).training.rank == 8


def test_save_replaces_sections_and_keeps_unknown_keys():
    _write({**FULL, "x_future_key": 1})
    gs.save({"paths": {"vae_path": "/v"}, "training": {"rank": 4}})
    raw = json.loads(gs.settings_path().read_text())
    assert raw["x_future_key"] == 1
    assert raw["vae_path"] == "/v"
    assert "dit_path" not in raw  # paths are replaced as a set
    assert raw["training"] == {"rank": 4}
    assert "thresholds" not in raw and "project" not in raw


def test_reset_keeps_installer_paths():
    _write(FULL)
    clean = gs.reset()
    assert clean["paths"] == {"diffusion_pipe_dir": "/opt/dp", "dit_path": "/m/dit.safetensors"}
    assert clean["training"] == clean["thresholds"] == clean["project"] == {}


def test_set_paths_cli_preserves_other_sections():
    _write(FULL)
    r = CliRunner().invoke(app, [
        "settings", "set-paths", "--diffusion-pipe-dir", "/new/dp",
        "--vae-path", "/new/vae",
    ])
    assert r.exit_code == 0, r.output
    clean = gs.load()
    assert clean["paths"]["diffusion_pipe_dir"] == "/new/dp"
    assert clean["paths"]["vae_path"] == "/new/vae"
    assert clean["paths"]["dit_path"] == "/m/dit.safetensors"
    flat = {k: v for k, v in FULL["training"].items() if k not in gs.PRESET_KEYS}
    assert clean["training"] == flat
    assert clean["project"] == FULL["project"]


def test_builtin_defaults_cover_exposed_fields():
    b = gs.builtin_defaults()
    assert "trigger_token" not in b["training"] and "dit_path" not in b["training"]
    assert b["training"]["rank"] == 32
    assert b["thresholds"]["detect"]["frame_stride"] == 4
    assert b["thresholds"]["tag"]["exclude_tags"] == []
    assert b["project"]["pause_before_tag"] is True
    assert "api_key" not in b["project"]["llm"]


def test_choice_fields_and_preset_are_policed():
    clean = gs.sanitize({"training": {"caption_mode": "mixd", "preset": "character",
                                      "optimizer_type": "AdamW8bitKahan"}})
    assert clean["training"] == {"optimizer_type": "AdamW8bitKahan"}


def test_corrupt_file_is_moved_aside_not_overwritten():
    gs.settings_path().parent.mkdir(parents=True, exist_ok=True)
    gs.settings_path().write_text('{"training": {"rank": 8},}')  # trailing comma
    assert gs.load()["training"] == {}
    assert "not valid JSON" in gs.file_problem()
    r = CliRunner().invoke(app, ["settings", "set-paths", "--vae-path", "/v"])
    assert r.exit_code == 0 and ".bad" in r.output
    bad = gs.settings_path().with_name("training-defaults.json.bad")
    assert bad.read_text() == '{"training": {"rank": 8},}'
    assert gs.load()["paths"] == {"vae_path": "/v"}
    assert gs.file_problem() is None


def test_preset_defaults_are_independent(tmp_path):
    _write({"presets": {"character": {"epochs": 80}}})
    assert gs.preset_values("character") == {
        "learning_rate": 5e-5, "gradient_accumulation_steps": 2, "epochs": 80,
    }
    # Style is untouched by the character default.
    assert gs.preset_values("style")["epochs"] == 40
    assert gs.preset_values("bogus") == {}
    p = Project.create(tmp_path / "p", name="p")
    assert (p.training.preset, p.training.epochs) == ("style", 40)


def test_preset_section_overrides_legacy_flat_value():
    clean = gs.sanitize({
        "training": {"epochs": 30},
        "presets": {"character": {"epochs": 70}, "style": {"bogus": 1, "epochs": True}},
    })
    assert clean["presets"] == {"style": {"epochs": 30}, "character": {"epochs": 70}}


def test_save_moves_legacy_flat_preset_keys_into_presets():
    _write({"training": {"epochs": 30, "rank": 8}})
    gs.save(gs.load())
    raw = json.loads(gs.settings_path().read_text())
    assert raw["training"] == {"rank": 8}
    assert raw["presets"] == {"style": {"epochs": 30}, "character": {"epochs": 30}}


def test_reset_clears_presets():
    _write({"presets": {"style": {"epochs": 30}}})
    assert gs.reset()["presets"] == {}
