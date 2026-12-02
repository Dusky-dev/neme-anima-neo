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

An older ``~/.neme-anima`` (from upstream neme-anima, or from this fork before
the move into the checkout) is never moved or written: the upstream app may
still be using it. The first time the checkout's state dir is created, the
old folder's global defaults and tag list are copied in
(:func:`state_dir`), and the server imports the old project list read-only
every time it lists projects (:mod:`neme_anima.server.registry`), so projects
made in either app show up in this one. The big folders (projects,
diffusion-pipe, weights) are only moved by ``neme-anima migrate-dirs``, which
also rewrites the paths that point at them.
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


# Files copied from an old state dir into a new checkout one. The project
# registry (db.sqlite) is not: its rows are imported on every listing instead.
SEEDED_STATE_FILES = ("training-defaults.json", "danbooru-tags.csv")


def state_dir() -> Path:
    """``$NEME_STATE_DIR``, else ``<repo>/.neme-anima``, else ``~/.neme-anima``.

    Creating ``<repo>/.neme-anima`` copies the global defaults and tag list
    from an existing ``~/.neme-anima``, which itself is left untouched.
    """
    env = os.environ.get("NEME_STATE_DIR")
    if env:
        return Path(env).expanduser()
    root = repo_root()
    legacy = legacy_state_dir()
    if root is None:
        return legacy
    target = root / STATE_DIR_NAME
    if not target.exists() and legacy.is_dir():
        _seed_state_dir(legacy, target)
    return target


def _seed_state_dir(legacy: Path, target: Path) -> None:
    try:
        target.mkdir(parents=True, exist_ok=True)
        for name in SEEDED_STATE_FILES:
            src = legacy / name
            if src.is_file() and not (target / name).exists():
                shutil.copy2(src, target / name)
    except OSError as e:
        logger.warning("could not copy settings from %s to %s (%s)", legacy, target, e)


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
