"""Manga / comic page sources: a folder of page images or a .cbz/.zip archive."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neme_anima.pages import (
    PageSequence,
    is_page_source,
    list_pages,
    open_source,
)


def _png_bytes(w: int, h: int, value: int, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    if mode == "L":
        Image.new("L", (w, h), value).save(buf, format="PNG")
    else:
        Image.new(mode, (w, h), (value, value, value)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def page_folder(tmp_path: Path) -> Path:
    d = tmp_path / "Vol.01"
    d.mkdir()
    # Natural order is 1, 2, 10 — a plain sort would put 10 before 2.
    (d / "page10.png").write_bytes(_png_bytes(30, 40, 10))
    (d / "page2.png").write_bytes(_png_bytes(20, 30, 2, mode="L"))
    (d / "page1.jpg").write_bytes(_png_bytes(10, 20, 1))
    (d / ".hidden.png").write_bytes(_png_bytes(5, 5, 99))
    (d / "notes.txt").write_text("not a page")
    (d / "sub").mkdir()
    (d / "sub" / "page0.png").write_bytes(_png_bytes(5, 5, 98))
    return d


@pytest.fixture
def page_archive(tmp_path: Path) -> Path:
    p = tmp_path / "Vol.02.cbz"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("chapter/002.png", _png_bytes(20, 10, 2))
        z.writestr("chapter/001.png", _png_bytes(10, 20, 1, mode="RGBA"))
        z.writestr("__MACOSX/chapter/._001.png", b"junk")
        z.writestr("chapter/ComicInfo.xml", "<ComicInfo/>")
        z.writestr("chapter/", "")
    return p


def test_is_page_source(page_folder: Path, page_archive: Path, tmp_path: Path):
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    assert is_page_source(page_folder)
    assert is_page_source(page_archive)
    assert is_page_source(tmp_path / "x.ZIP")
    assert not is_page_source(video)


def test_folder_pages_are_naturally_sorted_images_only(page_folder: Path):
    assert list_pages(page_folder) == [
        "page1.jpg", "page2.png", "page10.png", "sub/page0.png",
    ]


def test_volume_folder_reads_chapter_subfolders_in_order(tmp_path: Path):
    vol = tmp_path / "Vol.03"
    for ch in ("Ch.2", "Ch.10", "Ch.1"):
        (vol / ch).mkdir(parents=True)
        (vol / ch / "001.png").write_bytes(_png_bytes(4, 4, 1))
    (vol / ".git").mkdir()
    (vol / ".git" / "x.png").write_bytes(_png_bytes(4, 4, 1))
    assert list_pages(vol) == ["Ch.1/001.png", "Ch.2/001.png", "Ch.10/001.png"]
    assert PageSequence(vol).get(2).shape == (4, 4, 3)


def test_missing_source_fails_clearly(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="source missing"):
        open_source(tmp_path / "Vol.09")


def test_archive_pages_skip_junk_and_sort(page_archive: Path):
    assert list_pages(page_archive) == ["chapter/001.png", "chapter/002.png"]


def test_page_sequence_reads_rgb_pages_of_varying_size(page_folder: Path):
    seq = PageSequence(page_folder)
    assert len(seq) == seq.num_frames == 4
    assert seq.fps == 1.0
    p0, p1, p2 = seq.get(0), seq.get(1), seq.get(2)
    assert p0.shape == (20, 10, 3) and p0.dtype == np.uint8
    # Greyscale page comes back as 3-channel RGB.
    assert p1.shape == (30, 20, 3) and int(p1[0, 0, 0]) == 2
    assert p2.shape == (40, 30, 3)


def test_page_sequence_batch_is_a_list(page_archive: Path):
    seq = PageSequence(page_archive)
    batch = seq.get_batch([1, 0])
    assert isinstance(batch, list)
    assert [b.shape for b in batch] == [(10, 20, 3), (20, 10, 3)]
    assert seq.get_batch([]) == []


def test_page_sequence_iter_frames(page_folder: Path):
    seq = PageSequence(page_folder)
    assert [i for i, _ in seq.iter_frames()] == [0, 1, 2, 3]
    assert [i for i, _ in seq.iter_frames(start=1)] == [1, 2, 3]


def test_empty_page_source_is_an_error(tmp_path: Path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(ValueError, match="no page images"):
        PageSequence(d)


def test_open_source_picks_reader(page_folder: Path):
    assert isinstance(open_source(page_folder), PageSequence)


# ---------------- project integration ----------------

from neme_anima.storage.project import Project, source_stem  # noqa: E402


def test_source_stem_keeps_dots_in_folder_names(page_folder: Path, page_archive: Path):
    # Path("Vol.01").stem would be "Vol", so Vol.01 and Vol.02 would share
    # a cache dir and wipe each other's frames.
    assert source_stem(page_folder) == "Vol.01"
    assert source_stem(page_archive) == "Vol.02"
    assert source_stem("/videos/ep.01.mkv") == "ep.01"


def test_project_adds_page_folder_and_uses_full_name_as_stem(
    page_folder: Path, tmp_path: Path,
):
    project = Project.create(tmp_path / "proj", name="proj")
    project.add_source(page_folder)
    assert project.video_stem(0) == "Vol.01"


def test_project_refuses_folder_without_pages(tmp_path: Path):
    project = Project.create(tmp_path / "proj", name="proj")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no page images"):
        project.add_source(empty)


def test_import_folder_picks_up_cbz_but_not_zip(page_archive: Path, tmp_path: Path):
    # A .zip in a video folder is more likely a download than a comic: only
    # .cbz is picked up here; a .zip is added on its own (+ Manga / add-manga).
    (tmp_path / "ep01.mkv").write_bytes(b"")
    (tmp_path / "extras.zip").write_bytes(page_archive.read_bytes())
    project = Project.create(tmp_path / "proj", name="proj")
    added, _ = project.import_videos_from_folder(tmp_path)
    assert sorted(Path(s.path).name for s in added) == ["Vol.02.cbz", "ep01.mkv"]


def test_project_refuses_second_source_with_same_stem(page_folder: Path, tmp_path: Path):
    project = Project.create(tmp_path / "proj", name="proj")
    project.add_source(page_folder)
    other = tmp_path / "elsewhere" / "Vol.01.cbz"
    other.parent.mkdir()
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("1.png", _png_bytes(5, 5, 1))
    with pytest.raises(ValueError, match="already named"):
        project.add_source(other)


# ---------------- scan: one scene per page, one tracklet per figure ----------------

from neme_anima.config import Thresholds  # noqa: E402
from neme_anima.detect import Detection, DetectionKind, FrameDetections  # noqa: E402
from neme_anima.extraction_cache import cache_state  # noqa: E402
from neme_anima.output import OutputWriter  # noqa: E402
from neme_anima.pipeline import _scan_video  # noqa: E402


class _FakeDetector:
    """Two figures on page 0, one on page 2, none elsewhere."""

    def __init__(self, **_kw):
        pass

    def detect_frame(self, frame_idx, frame, with_faces=False):
        boxes = {0: [(0, 0, 5, 10), (5, 0, 10, 10)], 1: [], 2: [(1, 1, 8, 8)]}
        persons = tuple(
            Detection(kind=DetectionKind.PERSON, x1=a, y1=b, x2=c, y2=d,
                      label="person", score=0.9)
            for a, b, c, d in boxes.get(frame_idx, [])
        )
        return FrameDetections(frame_idx=frame_idx, persons=persons, faces=())


@pytest.fixture
def scanned(page_folder: Path, tmp_path: Path, monkeypatch):
    from neme_anima import pipeline as pipeline_mod

    def no_scenes(*_a, **_kw):
        raise AssertionError("PySceneDetect must not run on pages")

    monkeypatch.setattr(pipeline_mod, "Detector", _FakeDetector)
    monkeypatch.setattr(pipeline_mod, "detect_scenes", no_scenes)
    project = Project.create(tmp_path / "proj", name="proj")
    project.add_source(page_folder)
    thresholds = Thresholds()
    thresholds.track.min_tracklet_len = 3  # would drop every 1-item tracklet
    thresholds.detect.frame_stride = 4  # would skip pages 1-3
    writer = OutputWriter(project=project, video_stem="Vol.01")
    tracklets = _scan_video(
        project=project, source=project.sources[0], video_stem="Vol.01",
        vid=PageSequence(page_folder), thresholds=thresholds, writer=writer,
        progress=__import__("neme_anima.pipeline_progress", fromlist=["x"]).NULL_PROGRESS,
    )
    return project, writer, tracklets, thresholds


def test_scan_pages_makes_one_tracklet_per_figure(scanned):
    _project, writer, tracklets, _t = scanned
    assert [(t.scene_idx, t.tracklet_id, t.num_frames, t.start_frame) for t in tracklets] == [
        (0, 0, 1, 0), (0, 1, 1, 0), (2, 0, 1, 2),
    ]
    assert [s.index for s in writer.read_scenes()] == [0, 1, 2, 3]
    reread = writer.read_tracklets()
    assert [(t.scene_idx, t.tracklet_id, t.items[0].detection.bbox) for t in reread] == [
        (0, 0, (0, 0, 5, 10)), (0, 1, (5, 0, 10, 10)), (2, 0, (1, 1, 8, 8)),
    ]


def test_scan_pages_cache_goes_stale_when_pages_change(scanned, page_folder: Path):
    project, _w, _tr, thresholds = scanned
    assert cache_state(project=project, video_stem="Vol.01",
                       current_thresholds=thresholds) == "current"
    (page_folder / "page11.png").write_bytes(_png_bytes(5, 5, 11))
    assert cache_state(project=project, video_stem="Vol.01",
                       current_thresholds=thresholds) == "stale"


# ---------------- extract / re-process on a page source ----------------


class _FakeRouter:
    """Routes figure 0 of every page to the project's character, rejects the rest."""

    def __init__(self, *, refs_by_slug, cfg):
        self.slug = next(s for s, r in refs_by_slug.items() if r)

    def route_tracklet(self, tracklet, video):
        from neme_anima.identify import RoutedTrackletScore, TrackletScore, Verdict

        frames = video.get_batch([tracklet.start_frame])  # list for pages
        assert isinstance(frames, list)
        keep = tracklet.tracklet_id == 0
        score = TrackletScore(
            scene_idx=tracklet.scene_idx, tracklet_id=tracklet.tracklet_id,
            median_distance=0.1 if keep else 0.9, per_sample_distances=(0.1,),
            sampled_frame_idxs=(tracklet.start_frame,),
            verdict=Verdict.KEEP_HIGH if keep else Verdict.REJECT,
        )
        return RoutedTrackletScore(
            character_slug=self.slug if keep else None, score=score, per_character={},
        )

    def reference_features(self, slug):
        return []


@pytest.fixture
def stubbed_pipeline(monkeypatch):
    from neme_anima import pipeline as pipeline_mod
    from neme_anima.dedup import DedupReport

    monkeypatch.setattr(pipeline_mod, "Detector", _FakeDetector)
    monkeypatch.setattr(pipeline_mod, "MultiCharacterRouter", _FakeRouter)
    monkeypatch.setattr(
        pipeline_mod, "dedup_kept_for_video",
        lambda **_kw: DedupReport(inspected=0, groups_found=0, removed=0, threshold=0.02),
    )
    monkeypatch.setattr(pipeline_mod, "_run_tag_stage", lambda **_kw: None)
    return pipeline_mod


def _project_with_pages(tmp_path: Path, source: Path) -> Project:
    project = Project.create(tmp_path / "proj", name="proj")
    ref = tmp_path / "ref.png"
    ref.write_bytes(_png_bytes(8, 8, 50))
    project.add_ref(ref)
    project.add_source(source)
    return project


def test_extract_and_rerun_on_page_folder(stubbed_pipeline, page_folder: Path, tmp_path: Path):
    project = _project_with_pages(tmp_path, page_folder)
    stubbed_pipeline.run_extract(project=project, source_idx=0, release_models=False)
    kept = sorted(p.name for p in project.kept_dir.glob("*.png"))
    assert kept == [
        "Vol.01__s000_t000_f000000.png",
        "Vol.01__s002_t000_f000002.png",
    ]
    rejected = sorted(p.name for p in project.rejected_dir.glob("*.png"))
    assert rejected == ["Vol.01__s000_t001_f000000.png"]

    stubbed_pipeline.run_rerun(project=project, video_stem="Vol.01", release_models=False)
    assert sorted(p.name for p in project.kept_dir.glob("*.png")) == kept


def test_extract_on_cbz(stubbed_pipeline, page_archive: Path, tmp_path: Path, monkeypatch):
    # Archive pages: 0 has two figures, 1 has none (see _FakeDetector).
    project = _project_with_pages(tmp_path, page_archive)
    stubbed_pipeline.run_extract(project=project, source_idx=0, release_models=False)
    assert sorted(p.name for p in project.kept_dir.glob("*.png")) == [
        "Vol.02__s000_t000_f000000.png",
    ]


def test_batch_extract_mixes_page_sources(
    stubbed_pipeline, page_folder: Path, page_archive: Path, tmp_path: Path, monkeypatch,
):
    from neme_anima import dedup as dedup_mod
    from neme_anima.dedup import DedupReport
    from neme_anima.pipeline_batch import run_extract_batch

    monkeypatch.setattr(
        dedup_mod, "dedup_kept_for_video",
        lambda **_kw: DedupReport(inspected=0, groups_found=0, removed=0, threshold=0.02),
    )
    project = _project_with_pages(tmp_path, page_folder)
    project.add_source(page_archive)
    state = run_extract_batch(project=project, release_models=False)
    assert state.complete
    assert sorted(p.name for p in project.kept_dir.glob("*.png")) == [
        "Vol.01__s000_t000_f000000.png",
        "Vol.01__s002_t000_f000002.png",
        "Vol.02__s000_t000_f000000.png",
    ]


def test_kept_records_carry_the_identification_distance(
    stubbed_pipeline, page_folder: Path, tmp_path: Path,
):
    """Kept frames used to record ccip_distance=0.0 (frame selection doesn't
    measure it); they now carry the tracklet's routed median distance."""
    from neme_anima.storage.metadata import MetadataLog

    project = _project_with_pages(tmp_path, page_folder)
    stubbed_pipeline.run_extract(project=project, source_idx=0, release_models=False)
    kept = [r for r in MetadataLog(project.metadata_path).iter_records() if r.kept]
    assert kept and all(r.ccip_distance == pytest.approx(0.1) for r in kept)


def test_scan_pages_cache_ignores_video_only_settings(scanned):
    """A page scan uses only the detector thresholds: changing scene, track
    or frame-stride settings (for the project's videos) must not send the
    user back to a full re-detection of every manga source."""
    from dataclasses import replace

    project, _w, _tr, thresholds = scanned
    changed = replace(
        thresholds,
        scene=replace(thresholds.scene, threshold=thresholds.scene.threshold + 5),
        track=replace(thresholds.track, track_thresh=0.9),
        detect=replace(thresholds.detect, frame_stride=thresholds.detect.frame_stride + 3),
    )
    assert cache_state(project=project, video_stem="Vol.01",
                       current_thresholds=changed) == "current"
    stricter = replace(thresholds, detect=replace(thresholds.detect, person_score_min=0.9))
    assert cache_state(project=project, video_stem="Vol.01",
                       current_thresholds=stricter) == "stale"
