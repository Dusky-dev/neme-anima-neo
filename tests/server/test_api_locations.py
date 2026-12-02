"""GET /api/locations — absolute defaults for the UI to prefill."""

from __future__ import annotations

from pathlib import Path

from httpx import ASGITransport, AsyncClient

from neme_anima import locations
from neme_anima.server.app import create_app


async def test_locations_reports_checkout_projects_dir(tmp_path: Path):
    app = create_app(state_dir=tmp_path / "state")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        body = (await c.get("/api/locations")).json()
    assert body == {
        "projects_dir": str(locations.repo_root() / "projects"),
        "state_dir": str(tmp_path / "state"),
    }
