"""SQLite project registry — the global list of known projects."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from neme_anima.storage.project import Project

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    slug            TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    folder          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    last_opened_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS projects_last_opened ON projects(last_opened_at DESC);
-- Folders already looked at by import_from(), so a project removed here
-- isn't imported again from the other registry.
CREATE TABLE IF NOT EXISTS imported_folders (
    folder          TEXT PRIMARY KEY
);
"""


@dataclass(frozen=True)
class RegistryEntry:
    slug: str
    name: str
    folder: str
    created_at: str
    last_opened_at: str


class ProjectRegistry:
    """SQLite-backed list of known projects.

    The registry holds only POINTERS — slug, display name, folder path,
    timestamps. The authoritative project state lives in `<folder>/project.json`,
    so deleting a project from the registry does not delete its files.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def register(self, project: Project) -> RegistryEntry:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO projects (slug, name, folder, created_at, last_opened_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(slug) DO UPDATE SET "
                "name = excluded.name, folder = excluded.folder, "
                "last_opened_at = excluded.last_opened_at",
                (project.slug, project.name, str(project.root.resolve()),
                 project.created_at.isoformat(), now),
            )
        got = self.get(project.slug)
        assert got is not None
        return got

    def unregister(self, slug: str) -> None:
        with self._connect() as conn:
            # Remember the folder so import_from / import_folders don't add
            # the project back.
            conn.execute(
                "INSERT OR IGNORE INTO imported_folders (folder) "
                "SELECT folder FROM projects WHERE slug = ?", (slug,),
            )
            conn.execute("DELETE FROM projects WHERE slug = ?", (slug,))

    def get(self, slug: str) -> RegistryEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT slug, name, folder, created_at, last_opened_at "
                "FROM projects WHERE slug = ?", (slug,),
            ).fetchone()
        if row is None:
            return None
        return RegistryEntry(**dict(row))

    def list(self) -> list[RegistryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT slug, name, folder, created_at, last_opened_at "
                "FROM projects ORDER BY last_opened_at DESC"
            ).fetchall()
        return [RegistryEntry(**dict(r)) for r in rows]

    def touch(self, slug: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE projects SET last_opened_at = ? WHERE slug = ?",
                (datetime.now(UTC).isoformat(), slug),
            )

    def import_from(self, other_db: Path) -> int:
        """Add the projects listed in another registry that this one lacks.

        Used for ``~/.neme-anima/db.sqlite``, the registry of upstream
        neme-anima (and of this fork before its state moved into the
        checkout): the other app may still be running, so that file is only
        ever opened read-only. See :meth:`_adopt` for which rows are added.
        Returns the number of projects added.
        """
        other_db = Path(other_db)
        try:
            if not other_db.is_file() or other_db.resolve() == self.db_path.resolve():
                return 0
            src = sqlite3.connect(f"{other_db.resolve().as_uri()}?mode=ro", uri=True)
            try:
                rows = src.execute(
                    "SELECT slug, name, folder, created_at, last_opened_at FROM projects"
                ).fetchall()
            finally:
                src.close()
        except (OSError, sqlite3.Error) as e:
            logger.warning("could not read projects from %s: %s", other_db, e)
            return 0
        return self._adopt(
            (folder, lambda s=slug, n=name, c=created_at, o=last_opened_at: (s, n, c, o))
            for slug, name, folder, created_at, last_opened_at in rows
        )

    def import_folders(self, roots: list[Path]) -> int:
        """Add the projects found directly inside ``roots`` (``<root>/<name>/
        project.json``) that this registry lacks.

        Catches projects that no registry here knows about any more, e.g. one
        made in upstream neme-anima whose list was moved away by an earlier
        version of this checkout. See :meth:`_adopt` for which are added.
        """
        def candidates():
            for root in roots:
                try:
                    children = sorted(Path(root).iterdir())
                except OSError:
                    continue
                for child in children:
                    if (child / "project.json").is_file():
                        yield str(child.resolve()), lambda c=child: _row_from_folder(c)
        return self._adopt(candidates())

    def _adopt(self, candidates) -> int:
        """Register each ``(folder, row_fn)`` candidate not seen before.

        Each folder is considered once (``imported_folders``), and a folder
        whose project was removed from this registry is never re-added. A
        slug or folder already registered is left as it is, and a folder
        without a readable ``project.json`` is skipped and retried next time.
        ``row_fn()`` returns ``(slug, name, created_at, last_opened_at)``.
        """
        added = 0
        with self._connect() as conn:
            seen = {r[0] for r in conn.execute("SELECT folder FROM imported_folders")}
            for folder, row_fn in candidates:
                if folder in seen or not (Path(folder) / "project.json").is_file():
                    continue
                try:
                    slug, name, created_at, last_opened_at = row_fn()
                except Exception:  # noqa: BLE001 — unreadable project.json: retry later
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO imported_folders (folder) VALUES (?)", (folder,),
                )
                seen.add(folder)
                known = conn.execute(
                    "SELECT 1 FROM projects WHERE slug = ? OR folder = ?",
                    (slug, str(Path(folder).resolve())),
                ).fetchone()
                if known:
                    continue
                conn.execute(
                    "INSERT INTO projects (slug, name, folder, created_at, last_opened_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (slug, name, folder, created_at, last_opened_at),
                )
                added += 1
        return added


def _row_from_folder(folder: Path) -> tuple[str, str, str, str]:
    import json

    data = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    created = str(data["created_at"])
    return str(data["slug"]), str(data["name"]), created, created
