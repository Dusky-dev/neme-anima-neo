"""Move an older install's home-dir folders into the checkout.

Before :mod:`neme_anima.locations`, neme-anima kept its data in
``~/neme-projects``, ``~/diffusion-pipe`` and ``~/.cache/neme-anima/models``.
Those folders are referenced by absolute path from many places, so moving
them by hand breaks things. This module moves each one (never over an
existing, non-empty destination) and then rewrites every reference it knows:

* the project registry (``db.sqlite``) folder column;
* the global defaults file (trainer paths);
* every ``.json`` / ``.toml`` file in each registered project and in the moved
  projects folder (``project.json`` trainer paths, each run's ``run.toml`` and
  ``dataset.toml``, training state);
* absolute symlinks inside those projects (a run's staged dataset links to
  the project's kept frames);
* the scripts in diffusion-pipe's venv ``bin/`` (their ``#!`` lines and
  ``activate`` hold the venv's absolute path, so ``deepspeed`` would stop
  starting after a move).

The old state dir (``~/.neme-anima``) is never moved: upstream neme-anima
keeps using it, and this checkout imports its project list read-only. If it
still lists projects under ``~/neme-projects``, moving that folder makes them
show as missing in the upstream app; :func:`upstream_projects_affected`
counts them so the CLI can warn first.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from neme_anima import locations

REWRITE_SUFFIXES = (".json", ".toml")


@dataclass
class DirMove:
    label: str
    src: Path
    dest: Path
    # "move" (will move), "moved" (done), "missing" (nothing at src),
    # "same" (src already is dest), "blocked" (dest exists and isn't empty),
    # "symlink" (src is a link to another disk: left alone, it works as is)
    action: str


@dataclass
class MigrationReport:
    moves: list[DirMove]
    files_rewritten: list[Path] = field(default_factory=list)
    symlinks_rewritten: int = 0
    registry_rows: int = 0
    errors: list[str] = field(default_factory=list)


def _is_empty_dir(p: Path) -> bool:
    return p.is_dir() and not any(p.iterdir())


def _same(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def plan_moves() -> list[DirMove]:
    """What :func:`run_migration` would do."""
    if locations.repo_root() is None:
        return []
    out = []
    for label, src, dest in (
        ("projects", locations.legacy_projects_dir(), locations.projects_dir()),
        ("diffusion-pipe", locations.legacy_diffusion_pipe_dir(), locations.diffusion_pipe_dir()),
        ("training weights", locations.legacy_models_dir(), locations.models_dir()),
    ):
        if not src.exists():
            action = "missing"
        elif src.is_symlink():
            # Usually a folder kept on another disk on purpose; moving it
            # would copy all of it into the checkout. It keeps working.
            action = "symlink"
        elif _same(src, dest):
            action = "same"
        elif dest.exists() and not _is_empty_dir(dest):
            action = "blocked"
        else:
            action = "move"
        out.append(DirMove(label, src, dest, action))
    return out


def upstream_projects_affected(moves: list[DirMove]) -> list[str]:
    """Folders listed in ``~/.neme-anima``'s registry (the upstream app's)
    that a planned move would take away from under it."""
    db = locations.legacy_state_dir() / "db.sqlite"
    if not db.is_file() or _same(db.parent, locations.state_dir()):
        return []
    moving = [m.src for m in moves if m.action == "move"]
    try:
        conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
        try:
            folders = [r[0] for r in conn.execute("SELECT folder FROM projects")]
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return [f for f in folders if any(_is_within(Path(f), src) for src in moving)]


# ------------------------------------------------------------------ rewriting


def _variants(old: Path) -> list[str]:
    """Spellings of ``old`` that may appear in files: as given, resolved,
    and ``~/``-relative (the UI accepts ``~`` paths and stores them as typed)."""
    out = {str(old)}
    try:
        out.add(str(old.resolve()))
    except OSError:
        pass
    home = locations._home()
    for p in list(out):
        try:
            rel = Path(p).relative_to(home)
        except ValueError:
            continue
        out.add(f"~/{rel.as_posix()}")
    # Longest first so "/home/u/a/b" wins over "/home/u/a".
    return sorted(out, key=len, reverse=True)


def build_rewriter(mapping: dict[Path, Path]) -> Callable[[str], str]:
    """``str -> str`` that replaces each old prefix with its new folder.

    A prefix only matches as a whole path component (``~/neme-projects``
    never rewrites ``~/neme-projects-old``).
    """
    pairs = [(v, str(new)) for old, new in mapping.items() for v in _variants(old)]
    pairs.sort(key=lambda kv: len(kv[0]), reverse=True)
    if not pairs:
        return lambda s: s
    alternation = "|".join(re.escape(old) for old, _ in pairs)
    pattern = re.compile(rf"(?<![\w.~/-])(?:{alternation})(?=[/\\\"'\s,\]\}}]|$)")
    lookup = dict(pairs)
    return lambda s: pattern.sub(lambda m: lookup[m.group(0)], s)


def _rewrite_file(path: Path, rewrite: Callable[[str], str]) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    new = rewrite(text)
    if new == text:
        return False
    tmp = path.with_name(path.name + ".migrating")
    tmp.write_text(new, encoding="utf-8")
    try:
        os.chmod(tmp, path.stat().st_mode)
    except OSError:
        pass
    tmp.replace(path)
    return True


def _repoint_symlink(path: Path, rewrite: Callable[[str], str]) -> bool:
    target = os.readlink(path)
    if not os.path.isabs(target):
        return False
    new = rewrite(target)
    if new == target:
        return False
    path.unlink()
    os.symlink(new, path)
    return True


def _rewrite_tree(
    root: Path, rewrite: Callable[[str], str], report: MigrationReport,
    *, suffixes: Iterable[str] | None = REWRITE_SUFFIXES,
) -> None:
    """Rewrite text files (by suffix; ``None`` = every file) and absolute
    symlinks under ``root``. Symlinked directories aren't descended into."""
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                if p.is_symlink():
                    if _repoint_symlink(p, rewrite):
                        report.symlinks_rewritten += 1
                elif suffixes is None or p.suffix in suffixes:
                    if _rewrite_file(p, rewrite):
                        report.files_rewritten.append(p)
            except OSError as e:
                report.errors.append(f"{p}: {e}")


def _rewrite_registry(
    db: Path, rewrite: Callable[[str], str], report: MigrationReport,
) -> list[Path]:
    """Rewrite folder paths in the registry; return every registered folder."""
    if not db.is_file():
        return []
    folders: list[Path] = []
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT slug, folder FROM projects").fetchall()
        for slug, folder in rows:
            new = rewrite(folder)
            if new != folder:
                conn.execute("UPDATE projects SET folder = ? WHERE slug = ?", (new, slug))
                report.registry_rows += 1
            folders.append(Path(new))
    return folders


def run_migration(
    moves: list[DirMove], *, log: Callable[[str], None] = lambda _m: None,
) -> MigrationReport:
    report = MigrationReport(moves=moves)
    # Know every upstream project first, so the ones in a moved folder are
    # rewritten to their new place below instead of being lost.
    from neme_anima.server.registry import ProjectRegistry
    try:
        ProjectRegistry(locations.state_dir() / "db.sqlite").import_from(
            locations.legacy_state_dir() / "db.sqlite")
    except Exception as e:  # noqa: BLE001
        report.errors.append(f"could not import the old project list: {e}")
    mapping: dict[Path, Path] = {}
    for m in moves:
        if m.action != "move":
            continue
        log(f"moving {m.label}: {m.src} -> {m.dest}")
        try:
            if _is_empty_dir(m.dest):
                m.dest.rmdir()
            locations.move_dir(m.src, m.dest)
        except OSError as e:
            report.errors.append(f"could not move {m.src}: {e}")
            continue
        m.action = "moved"
        mapping[m.src] = m.dest
    if not mapping:
        return report

    rewrite = build_rewriter(mapping)
    state = locations.state_dir()

    # Global defaults (trainer paths) and the registry.
    for p in state.glob("*.json"):
        if _rewrite_file(p, rewrite):
            report.files_rewritten.append(p)
    folders = _rewrite_registry(state / "db.sqlite", rewrite, report)

    # Every project: its own files and the run symlinks into it.
    roots: list[Path] = []
    for m in moves:
        if m.action == "moved" and m.label == "projects":
            roots.append(m.dest)
    for f in folders:
        if f.is_dir() and not any(_is_within(f, r) for r in roots):
            roots.append(f)
    for r in roots:
        log(f"rewriting paths under {r}")
        _rewrite_tree(r, rewrite, report)

    # diffusion-pipe's venv scripts carry the venv's absolute path.
    for m in moves:
        if m.action == "moved" and m.label == "diffusion-pipe":
            for venv in (m.dest / ".venv", m.dest / "venv"):
                if (venv / "bin").is_dir():
                    log(f"relocating venv scripts in {venv}")
                    _rewrite_tree(venv / "bin", rewrite, report, suffixes=None)

    # ~/.cache/neme-anima is empty once the weights moved out.
    cache_parent = locations.legacy_models_dir().parent
    if _is_empty_dir(cache_parent):
        cache_parent.rmdir()
    return report


def _is_within(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


__all__ = [
    "DirMove", "MigrationReport", "build_rewriter", "plan_moves", "run_migration",
    "upstream_projects_affected",
]
