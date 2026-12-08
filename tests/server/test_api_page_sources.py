"""Source routes for manga sources (a folder of pages or a .cbz archive)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from neme_anima.server.app import create_app
from neme_anima.storage.project import Project


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project.create(tmp_path / "p", name="p")


@pytest.fixture
def pages(tmp_path: Path) -> Path:
    d = tmp_path / "Vol.01"
    d.mkdir()
    for i in (1, 2, 3):
        (d / f"{i:03d}.png").write_bytes(_png(600, 900))
    return d


@pytest.fixture
async def client(tmp_path: Path, project: Project):
    app = create_app(state_dir=tmp_path / "state")
    app.state.registry.register(project)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_add_page_folder_and_cbz(client, project: Project, pages: Path, tmp_path: Path):
    cbz = tmp_path / "Vol.02.cbz"
    with zipfile.ZipFile(cbz, "w") as z:
        z.writestr("1.png", _png(10, 10))
    empty = tmp_path / "empty"
    empty.mkdir()
    resp = await client.post(
        f"/api/projects/{project.slug}/sources",
        json={"paths": [str(pages), str(cbz), str(empty)]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["added"]) == 2
    assert body["skipped"] == [str(empty.resolve())]


async def test_project_view_marks_page_sources(
    client, project: Project, pages: Path, tmp_path: Path,
):
    vid = tmp_path / "ep01.mkv"
    vid.write_bytes(b"")
    project.add_source(pages)
    project.add_source(vid)
    resp = await client.get(f"/api/projects/{project.slug}")
    assert resp.status_code == 200
    src = resp.json()["sources"]
    assert (src[0]["kind"], src[0]["page_count"]) == ("pages", 3)
    assert (src[1]["kind"], src[1]["page_count"]) == ("video", None)


async def test_thumbnail_is_first_page(client, project: Project, pages: Path):
    project.add_source(pages)
    resp = await client.get(f"/api/projects/{project.slug}/sources/0/thumbnail")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"
    img = Image.open(io.BytesIO(resp.content))
    assert max(img.size) == 320
    assert (project.root / ".thumbs" / "Vol.01.jpg").is_file()


@pytest.mark.parametrize(("method", "route", "body"), [
    ("get", "duration", None),
    ("get", "stream", None),
    ("post", "convert?mode=remux", None),
    ("get", "preview?mode=remux", None),
    ("put", "segments", {"segments": []}),
    ("post", "capture-frame", {"time_seconds": 0}),
])
async def test_video_only_routes_refuse_page_sources(
    client, project: Project, pages: Path, method: str, route: str, body,
):
    project.add_source(pages)
    url = f"/api/projects/{project.slug}/sources/0/{route}"
    kwargs = {"json": body} if body is not None else {}
    resp = await getattr(client, method)(url, **kwargs)
    assert resp.status_code == 400
    assert "manga" in resp.json()["detail"]


async def test_add_manga_refuses_non_page_sources_with_reasons(
    client, project: Project, pages: Path, tmp_path: Path,
):
    cbr = tmp_path / "Vol.03.cbr"
    cbr.write_bytes(b"Rar!")
    vid = tmp_path / "ep01.mkv"
    vid.write_bytes(b"")
    missing = tmp_path / "Vol.09"
    resp = await client.post(
        f"/api/projects/{project.slug}/sources",
        json={"paths": [str(cbr), str(vid), str(missing), str(pages)], "manga": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["added"] == [str(pages.resolve())]
    reasons = body["reasons"]
    assert "extract" in reasons[str(cbr.resolve())]
    assert "not a folder" in reasons[str(vid.resolve())]
    assert "not found" in reasons[str(missing.resolve())]
    assert len(Project.load(project.root).sources) == 1


async def test_unsupported_comic_format_is_never_added_as_a_video(
    client, project: Project, tmp_path: Path,
):
    pdf = tmp_path / "Vol.04.pdf"
    pdf.write_bytes(b"%PDF")
    resp = await client.post(
        f"/api/projects/{project.slug}/sources", json={"paths": [str(pdf)]},
    )
    assert resp.json()["added"] == []
    assert "extract" in resp.json()["reasons"][str(pdf.resolve())]
