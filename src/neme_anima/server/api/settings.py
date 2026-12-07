"""REST routes for /api/settings/global — defaults for new projects.

Strict on write: a PUT with an unknown key or a wrong type (``true`` for a
number, ``"5"`` for an int) is rejected with 422 instead of being stored and
silently dropped later. The file itself is read leniently by
:mod:`neme_anima.global_settings`, so a hand edit can't break anything.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from neme_anima import global_settings as gs
from neme_anima.server.api.training import TrainingConfigBody

router = APIRouter(prefix="/api/settings", tags=["settings"])


class _GlobalTrainingBody(TrainingConfigBody):
    """Same fields and types as the per-project training PATCH, strict."""

    model_config = ConfigDict(strict=True, extra="forbid")

    @model_validator(mode="after")
    def _no_per_character_fields(self) -> _GlobalTrainingBody:
        bad = sorted(k for k in gs.TRAINING_DENY if getattr(self, k, None) is not None)
        if bad:
            raise ValueError(
                f"not allowed as a global default: {', '.join(bad)} "
                "(trigger tokens and presets are per project; trainer paths go "
                "under 'paths')",
            )
        per_preset = sorted(k for k in gs.PRESET_KEYS if getattr(self, k, None) is not None)
        if per_preset:
            raise ValueError(
                f"{', '.join(per_preset)} are set per preset: put them under "
                "'presets.style' / 'presets.character'",
            )
        for key, choices in gs.TRAINING_CHOICES.items():
            v = getattr(self, key, None)
            if v is not None and v not in choices:
                raise ValueError(f"{key} must be one of: {', '.join(choices)}")
        return self


class _GlobalPresetBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    learning_rate: float | None = None
    gradient_accumulation_steps: int | None = None
    epochs: int | None = None


class _GlobalPresetsBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    style: _GlobalPresetBody | None = None
    character: _GlobalPresetBody | None = None


class _GlobalLLMBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    enabled: bool | None = None
    endpoint: str | None = None
    model: str | None = None
    prompt: str | None = None
    disable_thinking: bool | None = None


class _GlobalProjectBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    pause_before_tag: bool | None = None
    auto_delete_rejected: bool | None = None
    tag_autocomplete: bool | None = None
    llm: _GlobalLLMBody | None = None


class _GlobalPathsBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    diffusion_pipe_dir: str | None = None
    dit_path: str | None = None
    vae_path: str | None = None
    llm_path: str | None = None


class GlobalSettingsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paths: dict[str, Any] = {}
    training: dict[str, Any] = {}
    presets: dict[str, Any] = {}
    thresholds: dict[str, Any] = {}
    project: dict[str, Any] = {}


def _validate(body: GlobalSettingsBody) -> dict[str, Any]:
    builtin = gs.builtin_defaults()
    try:
        paths = _GlobalPathsBody.model_validate(body.paths).model_dump(exclude_none=True)
        training = _GlobalTrainingBody.model_validate(body.training).model_dump(
            exclude_none=True,
        )
        project = _GlobalProjectBody.model_validate(body.project).model_dump(
            exclude_none=True,
        )
        presets = {
            name: values
            for name, values in _GlobalPresetsBody.model_validate(body.presets)
            .model_dump(exclude_none=True).items()
            if values
        }
    except ValidationError as e:
        detail = e.errors(include_url=False, include_context=False)
        raise HTTPException(status_code=422, detail=detail) from e

    thresholds: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for section, values in body.thresholds.items():
        if section not in gs.THRESHOLD_FIELDS:
            problems.append(f"unknown threshold section: {section}")
            continue
        if not isinstance(values, dict):
            problems.append(f"thresholds.{section} must be an object")
            continue
        for k, v in values.items():
            if k not in gs.THRESHOLD_FIELDS[section]:
                problems.append(f"thresholds.{section}.{k} can't be a global default")
            elif not gs._same_kind(builtin["thresholds"][section][k], v):
                problems.append(f"thresholds.{section}.{k}: wrong type {type(v).__name__}")
            else:
                thresholds.setdefault(section, {})[k] = v
    if problems:
        raise HTTPException(status_code=422, detail=problems)
    return {
        "paths": {k: v for k, v in paths.items() if v},
        "training": training,
        "presets": presets,
        "thresholds": thresholds,
        "project": project,
    }


def _response(settings: dict[str, Any]) -> dict:
    return {
        "settings": settings,
        "builtin": gs.builtin_defaults(),
        "choices": {k: list(v) for k, v in gs.TRAINING_CHOICES.items()},
        "path": str(gs.settings_path()),
        # Set when the file exists but can't be parsed: its values are being
        # ignored, and the next save moves it aside to <name>.bad.
        "file_problem": gs.file_problem(),
    }


@router.get("/global")
async def get_global() -> dict:
    return _response(gs.load())


@router.put("/global")
async def put_global(body: GlobalSettingsBody) -> dict:
    """Replace the global defaults. Affects projects created from now on."""
    return _response(gs.save(_validate(body)))


@router.delete("/global")
async def reset_global() -> dict:
    """Back to built-in defaults (installer trainer paths are kept)."""
    return _response(gs.reset())
