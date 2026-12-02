"""Where neme-anima keeps its files by default.

A source checkout keeps everything inside the checkout instead of scattering
folders across the home directory:

==========================  ============================  ==================
what                        default (checkout)            override
==========================  ============================  ==================
server state (registry,     ``<repo>/.neme-anima``        ``$NEME_STATE_DIR``
global defaults, tag list)
new projects                ``<repo>/projects``           folder typed in UI
diffusion-pipe clone        ``<repo>/diffusion-pipe``     ``$DIFFUSION_PIPE_DIR``
Anima training weights      ``<repo>/models``             ``$MODELS_DIR``
==========================  ============================  ==================

``<repo>`` is the checkout this package was imported from (``uv sync``
installs the project editable, so ``__file__`` sits under ``<repo>/src``).
A non-editable install has no checkout, and falls back to the old home
locations (``~/.neme-anima``, ``~/neme-projects``, ``~/diffusion-pipe``,
``~/.cache/neme-anima/models``).

The state dir is the one location that moves by itself: when the checkout's
``.neme-anima`` doesn't exist yet and ``~/.neme-anima`` does, the old folder is
moved into the checkout the first time it's needed, so the project list
survives the switch. If that move fails, the old folder keeps being used.
The big folders (projects, diffusion-pipe, weights) are only moved by
``neme-anima migrate-dirs``, which also rewrites the paths that point at them.
"""

from __future__ import annotations

import logging
import os
import shutil
from functools import cache
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_DIR_NAME = ".neme-anima"


def _checkout_at(root: Path) -> Path | None:
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    return root if 'name = "neme-anima"' in text else None


@cache
def repo_root() -> Path | None:
    """The source checkout this package runs from, or None if installed."""
    return _checkout_at(Path(__file__).resolve().parents[2])


def _home() -> Path:
    return Path.home()


def legacy_state_dir() -> Path:
    return _home() / STATE_DIR_NAME


def legacy_projects_dir() -> Path:
    return _home() / "neme-projects"


def legacy_diffusion_pipe_dir() -> Path:
    return _home() / "diffusion-pipe"


def legacy_models_dir() -> Path:
    return _home() / ".cache" / "neme-anima" / "models"


def _under_repo(name: str, legacy: Path) -> Path:
    root = repo_root()
    return root / name if root is not None else legacy


def projects_dir() -> Path:
    return _under_repo("projects", legacy_projects_dir())


def diffusion_pipe_dir() -> Path:
    env = os.environ.get("DIFFUSION_PIPE_DIR")
    if env:
        return Path(env).expanduser()
    return _under_repo("diffusion-pipe", legacy_diffusion_pipe_dir())


def models_dir() -> Path:
    env = os.environ.get("MODELS_DIR")
    return Path(env).expanduser() if env else _under_repo("models", legacy_models_dir())


def state_dir() -> Path:
    """``$NEME_STATE_DIR``, else ``<repo>/.neme-anima`` (adopting a legacy
    ``~/.neme-anima`` once), else ``~/.neme-anima``."""
    env = os.environ.get("NEME_STATE_DIR")
    if env:
        return Path(env).expanduser()
    root = repo_root()
    legacy = legacy_state_dir()
    if root is None:
        return legacy
    target = root / STATE_DIR_NAME
    if target.exists():
        return target
    if legacy.is_dir():
        try:
            move_dir(legacy, target)
        except OSError as e:
            logger.warning(
                "could not move %s to %s (%s); still using the old folder",
                legacy, target, e,
            )
            return legacy
        logger.warning("moved %s to %s", legacy, target)
    return target


def move_dir(src: Path, dest: Path) -> None:
    """Move a directory without ever leaving a half-written ``dest``.

    Same filesystem: one atomic rename. Across filesystems: copy to a
    temporary sibling, rename it into place, then remove ``src`` (best
    effort — if that fails, ``dest`` is still complete).
    """
    if dest.exists():
        raise FileExistsError(str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dest)
        return
    except OSError as e:
        import errno
        if e.errno != errno.EXDEV:
            raise
    tmp = dest.with_name(dest.name + ".moving")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        shutil.copytree(src, tmp, symlinks=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    os.rename(tmp, dest)
    shutil.rmtree(src, ignore_errors=True)


__all__ = [
    "diffusion_pipe_dir",
    "legacy_diffusion_pipe_dir",
    "legacy_models_dir",
    "legacy_projects_dir",
    "legacy_state_dir",
    "models_dir",
    "move_dir",
    "projects_dir",
    "repo_root",
    "state_dir",
]
