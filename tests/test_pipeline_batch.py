"""Stage-major batch extraction + crash recovery (``pipeline_batch``).

The orchestration tests stub the per-video GPU steps so they run in
milliseconds and can inject crashes at exact points; one gpu-marked test
runs the real models over two tiny synthetic videos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neme_anima import pipeline_batch as pb
from neme_anima.pipeline_progress import PipelineProgress
from neme_anima.storage.project import Project


class _Crash(BaseException):
    """Simulates a hard interruption (kill / power cut): not an Exception, so
    the batch's per-video error handling can't swallow it."""


class _RecordingProgress(PipelineProgress):
    def __init__(self) -> None:
        self.pauses = 0
        self.finished: dict | None = None
        self.failed: list[tuple[str, str]] = []

    def wait_for_resume(self, *, message: str = "") -> None:
        self.pauses += 1

    def finish(self, summary: dict | None = None) -> None:
        self.finished = summary

    def stage_fail(self, key: str, error: str) -> None:
        self.failed.append((key, error))


def _png(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(path)
    return path


@pytest.fixture
def project(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "proj", name="proj")
    p.add_ref(_png(tmp_path / "ref.png"))
    for name in ("ep1", "ep2", "ep3"):
        f = tmp_path / f"{name}.mp4"
        f.write_bytes(b"not really a video")
        p.add_source(f)
    p.pause_before_tag = False
    p.save()
    return p


@pytest.fixture
def calls(monkeypatch) -> list[tuple[str, str]]:
    """Stub the three per-video steps + model release; record call order."""
    log: list[tuple[str, str]] = []

    def scan_one(project, idx, stem, thresholds, progress):
        log.append(("scan", stem))

    def identify_one(project, idx, stem, thresholds, progress):
        log.append(("identify", stem))
        return 2, 1

    def tag_stage(*, project, video_stem, skip_already_tagged, pause, **_kw):
        assert pause is False
        assert skip_already_tagged is True
        log.append(("tag", video_stem))

    monkeypatch.setattr(pb, "_scan_one", scan_one)
    monkeypatch.setattr(pb, "_identify_one", identify_one)
    monkeypatch.setattr("neme_anima.pipeline._run_tag_stage", tag_stage)
    monkeypatch.setattr(
        "neme_anima.pipeline._release_pipeline_models",
        lambda: log.append(("release", "")),
    )
    return log


# ---------------- state file ----------------


def test_state_roundtrip_and_atomic_save(project: Project):
    st = pb.new_batch_state(project, [0, 1, 1, 2])
    assert st.stems == ["ep1", "ep2", "ep3"]  # duplicates collapse
    st.videos["ep2"].identify = "done"
    st.phase = "identify"
    pb.save_batch_state(project, st)
    assert not pb.batch_state_path(project).with_suffix(".json.tmp").exists()
    back = pb.load_batch_state(project)
    assert back is not None
    assert back.batch_id == st.batch_id
    assert back.phase == "identify"
    assert back.videos["ep2"].identify == "done"


def test_unreadable_or_foreign_state_reads_as_none(project: Project):
    path = pb.batch_state_path(project)
    path.write_text("{not json")
    assert pb.load_batch_state(project) is None
    path.write_text('{"batch_id": "x", "version": 999}')
    assert pb.load_batch_state(project) is None


def test_new_batch_rejects_bad_index(project: Project):
    with pytest.raises(IndexError):
        pb.new_batch_state(project, [7])


# ---------------- orchestration ----------------


def test_runs_stage_major_and_releases_between_phases(project, calls):
    progress = _RecordingProgress()
    state = pb.run_extract_batch(project=project, progress=progress)
    assert state.complete
    order = [c for c in calls]
    assert order == [
        ("scan", "ep1"), ("scan", "ep2"), ("scan", "ep3"), ("release", ""),
        ("identify", "ep1"), ("identify", "ep2"), ("identify", "ep3"), ("release", ""),
        ("tag", "ep1"), ("tag", "ep2"), ("tag", "ep3"), ("release", ""),
    ]
    assert progress.finished == {"kept": 6, "rejected": 3, "videos": 3, "failed": 0}
    assert pb.load_batch_state(project).phase == "done"


def test_subset_of_sources(project, calls):
    pb.run_extract_batch(project=project, source_indices=[2, 0])
    assert [c for c in calls if c[0] == "scan"] == [("scan", "ep3"), ("scan", "ep1")]


def test_current_cache_skips_scan(project, calls, monkeypatch):
    monkeypatch.setattr(
        pb, "cache_state",
        lambda *, project, video_stem, current_thresholds:
            "current" if video_stem == "ep2" else "none",
    )
    state = pb.run_extract_batch(project=project)
    assert ("scan", "ep2") not in calls
    assert ("identify", "ep2") in calls  # still re-identified
    assert state.videos["ep2"].scan == "skipped"


def test_one_failing_video_does_not_sink_the_batch(project, calls, monkeypatch):
    def scan_one(project, idx, stem, thresholds, progress):
        if stem == "ep2":
            raise RuntimeError("corrupt file")
        calls.append(("scan", stem))

    monkeypatch.setattr(pb, "_scan_one", scan_one)
    state = pb.run_extract_batch(project=project)
    assert state.complete
    assert state.videos["ep2"].scan == "failed"
    assert "corrupt file" in (state.videos["ep2"].error or "")
    assert ("identify", "ep2") not in calls
    assert ("tag", "ep3") in calls


def test_missing_refs_fail_before_any_gpu_work(project, calls):
    # Opt the only ref out for ep2: it must fail in setup, not after a scan.
    ref = project.characters[0].refs[0].path
    project.set_excluded_refs(1, [ref], character_slug=project.characters[0].slug)
    state = pb.run_extract_batch(project=project)
    assert state.videos["ep2"].scan == "failed"
    assert ("scan", "ep2") not in calls


def test_crash_mid_identify_resumes_without_redoing_finished_videos(
    project, calls, monkeypatch,
):
    real_identify = pb._identify_one

    def crashing(project, idx, stem, thresholds, progress):
        if stem == "ep2":
            raise _Crash()
        return real_identify(project, idx, stem, thresholds, progress)

    monkeypatch.setattr(pb, "_identify_one", crashing)
    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project)

    st = pb.load_batch_state(project)
    assert st.phase == "identify"
    assert st.videos["ep1"].identify == "done"
    assert st.videos["ep2"].identify == "pending"

    calls.clear()
    monkeypatch.setattr(pb, "_identify_one", real_identify)
    state = pb.run_extract_batch(project=project, resume=True)
    assert state.complete
    assert [c for c in calls if c[0] == "scan"] == []
    assert [c for c in calls if c[0] == "identify"] == [
        ("identify", "ep2"), ("identify", "ep3"),
    ]
    assert [c[1] for c in calls if c[0] == "tag"] == ["ep1", "ep2", "ep3"]


def test_crash_mid_scan_resumes_scan(project, calls, monkeypatch):
    real_scan = pb._scan_one

    def crashing(project, idx, stem, thresholds, progress):
        if stem == "ep3":
            raise _Crash()
        return real_scan(project, idx, stem, thresholds, progress)

    monkeypatch.setattr(pb, "_scan_one", crashing)
    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project)
    calls.clear()
    monkeypatch.setattr(pb, "_scan_one", real_scan)
    # Pretend ep1/ep2's caches were stamped by the crashed run.
    monkeypatch.setattr(
        pb, "cache_state",
        lambda *, project, video_stem, current_thresholds:
            "current" if video_stem in ("ep1", "ep2") else "none",
    )
    pb.run_extract_batch(project=project, resume=True)
    assert [c for c in calls if c[0] == "scan"] == [("scan", "ep3")]


def test_gate_pauses_once_and_survives_restart(project, calls, monkeypatch):
    project.pause_before_tag = True
    project.save()

    class _DieAtGate(_RecordingProgress):
        def wait_for_resume(self, *, message: str = "") -> None:
            raise _Crash()  # server killed while parked at the gate

    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project, progress=_DieAtGate())
    assert pb.load_batch_state(project).phase == "awaiting_tag"

    calls.clear()
    progress = _RecordingProgress()
    state = pb.run_extract_batch(project=project, resume=True, progress=progress)
    assert state.complete
    assert progress.pauses == 1  # back at the gate, not re-identifying
    assert [c[0] for c in calls if c[0] != "release"] == ["tag", "tag", "tag"]


def test_should_stop_saves_resumable_state(project, calls):
    seen: list[str] = []

    def stop() -> bool:
        seen.append("x")
        return len([c for c in calls if c[0] == "scan"]) >= 2

    state = pb.run_extract_batch(project=project, should_stop=stop)
    assert not state.complete
    saved = pb.load_batch_state(project)
    assert saved.phase == "scan"
    assert [c for c in calls if c[0] == "identify"] == []
    calls.clear()
    pb.run_extract_batch(project=project, resume=True)
    assert ("identify", "ep1") in calls


def test_resume_without_state_errors(project, calls):
    progress = _RecordingProgress()
    with pytest.raises(ValueError, match="no interrupted batch"):
        pb.run_extract_batch(project=project, resume=True, progress=progress)
    assert progress.failed and progress.failed[0][0] == "setup"


def test_resume_of_finished_batch_errors(project, calls):
    pb.run_extract_batch(project=project)
    with pytest.raises(ValueError, match="already finished"):
        pb.run_extract_batch(project=project, resume=True)


def test_removed_source_marked_failed_on_resume(project, calls, monkeypatch):
    def crashing(project, idx, stem, thresholds, progress):
        raise _Crash()

    monkeypatch.setattr(pb, "_identify_one", crashing)
    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project)
    project.remove_source(1)  # ep2
    monkeypatch.undo()
    # Re-stub everything after undo (undo cleared the fixture's stubs too).
    monkeypatch.setattr(pb, "_identify_one", lambda *a: (1, 0))
    monkeypatch.setattr("neme_anima.pipeline._run_tag_stage", lambda **kw: None)
    monkeypatch.setattr("neme_anima.pipeline._release_pipeline_models", lambda: None)
    state = pb.run_extract_batch(project=project, resume=True)
    assert state.complete
    assert state.videos["ep2"].failed
    assert "no longer in project" in state.videos["ep2"].error


def test_models_released_between_phases_even_when_queue_keeps_them(project, calls):
    # release_models=False (another job for this project is queued) must only
    # skip the FINAL release, never the between-phase ones.
    pb.run_extract_batch(project=project, release_models=False)
    kinds = [c[0] for c in calls]
    assert kinds.count("release") == 2
    assert kinds[-1] == "tag"
    assert kinds.index("release") < kinds.index("identify")


def test_resume_never_demotes_identified_video(project, calls, monkeypatch):
    project.pause_before_tag = True
    project.save()

    class _DieAtGate(_RecordingProgress):
        def wait_for_resume(self, *, message: str = "") -> None:
            raise _Crash()

    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project, progress=_DieAtGate())
    # ep1's video goes missing and its ref is opted out — neither matters
    # for tagging, which is all that's left.
    Path(project.sources[0].path).unlink()
    ref = project.characters[0].refs[0].path
    project.set_excluded_refs(0, [ref], character_slug=project.characters[0].slug)
    calls.clear()
    state = pb.run_extract_batch(project=project, resume=True)
    assert state.videos["ep1"].identify == "done"
    assert state.videos["ep1"].tag == "done"
    assert ("tag", "ep1") in calls


# ---------------- file-level: real wipe / identify / tag ----------------


def _record(stem: str, i: int, slug: str = "default"):
    from neme_anima.storage.metadata import FrameRecord

    return FrameRecord(
        filename=f"{stem}__s0_t{i}_f{i}", kept=True, scene_idx=0, tracklet_id=i,
        frame_idx=i, timestamp_seconds=0.0, bbox=(0, 0, 8, 8), ccip_distance=0.1,
        sharpness=1.0, visibility=1.0, aspect=1.0, score=1.0, video_stem=stem,
        character_slug=slug,
    )


@pytest.fixture
def file_level(project, monkeypatch):
    """Real _identify_one (wipe + write + dedup hook) and real tag stage, with
    the model-backed pieces replaced: identify writes 3 kept frames per video,
    dedup removes nothing, the tagger returns fixed tags."""
    from neme_anima import pipeline
    from neme_anima.output import OutputWriter

    log: list[tuple[str, str]] = []

    def identify_and_save(*, project, video_stem, writer, **_kw):
        log.append(("identify", video_stem))
        for i in range(3):
            writer.write_kept_image(_record(video_stem, i), np.zeros((16, 16, 3), np.uint8))
        return 3, 0

    class _Report:
        removed = 0

    class _Tagger:
        def __init__(self, cfg):
            pass

        def tag(self, arr):
            return type("R", (), {"text": "auto, tags"})()

    class _Video:
        def __init__(self, path):
            pass

    monkeypatch.setattr(pb, "_scan_one", lambda *a: log.append(("scan", a[2])))
    monkeypatch.setattr(pipeline, "_identify_and_save", identify_and_save)
    monkeypatch.setattr(pipeline, "Tagger", _Tagger)
    monkeypatch.setattr(pipeline, "_release_pipeline_models", lambda: None)
    monkeypatch.setattr("neme_anima.dedup.dedup_kept_for_video", lambda **kw: _Report())
    monkeypatch.setattr("neme_anima.video.Video", _Video)
    monkeypatch.setattr(OutputWriter, "read_tracklets", lambda self: [])
    return log


def test_frames_deleted_at_gate_stay_deleted_after_crash(project, file_level):
    project.pause_before_tag = True
    project.save()
    victim = project.kept_dir / "ep2__s0_t1_f1.png"

    class _CurateThenDie(_RecordingProgress):
        def wait_for_resume(self, *, message: str = "") -> None:
            # The user deletes a frame during review; then the server dies.
            victim.unlink()
            victim.with_suffix(".txt").unlink()
            raise _Crash()

    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project, progress=_CurateThenDie())
    assert len(list(project.kept_dir.glob("*.png"))) == 8

    file_level.clear()
    state = pb.run_extract_batch(project=project, resume=True, progress=_RecordingProgress())
    assert state.complete
    assert [c for c in file_level if c[0] == "identify"] == []  # nothing re-identified
    assert not victim.exists()
    pngs = sorted(project.kept_dir.glob("*.png"))
    assert len(pngs) == 8
    for png in pngs:
        assert png.with_suffix(".txt").read_text().startswith("auto, tags")


def test_resume_leaves_out_video_curated_since_the_crash(project, file_level, monkeypatch):
    real_identify_one = pb._identify_one

    def crash_at_ep2(project, idx, stem, thresholds, progress):
        if stem == "ep2":
            raise _Crash()
        return real_identify_one(project, idx, stem, thresholds, progress)

    monkeypatch.setattr(pb, "_identify_one", crash_at_ep2)
    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project)
    st = pb.load_batch_state(project)
    assert st.videos["ep2"].identify_started  # crashed inside identify → redo OK
    assert not st.videos["ep3"].identify_started

    # Meanwhile the user extracts + curates ep3 on its own.
    from neme_anima.output import OutputWriter
    w = OutputWriter(project=project, video_stem="ep3")
    w.write_kept_image(_record("ep3", 7), np.zeros((16, 16, 3), np.uint8))
    (project.kept_dir / "ep3__s0_t7_f7.txt").write_text("hand, curated")

    monkeypatch.setattr(pb, "_identify_one", real_identify_one)
    state = pb.run_extract_batch(project=project, resume=True)
    assert state.complete
    assert state.videos["ep2"].identify == "done"  # redone: it had started
    assert state.videos["ep3"].identify == "failed"
    assert "left out" in state.videos["ep3"].error
    assert (project.kept_dir / "ep3__s0_t7_f7.txt").read_text() == "hand, curated"
    assert not (project.kept_dir / "ep3__s0_t0_f0.png").exists()


def test_resume_keeps_videos_the_user_opted_in_to_wipe(project, file_level, monkeypatch):
    from neme_anima.output import OutputWriter

    # ep3 already has kept frames and the user ticked it for the batch.
    OutputWriter(project=project, video_stem="ep3").write_kept_image(
        _record("ep3", 7), np.zeros((16, 16, 3), np.uint8),
    )
    real_identify_one = pb._identify_one

    def crash_at_ep2(project, idx, stem, thresholds, progress):
        if stem == "ep2":
            raise _Crash()
        return real_identify_one(project, idx, stem, thresholds, progress)

    monkeypatch.setattr(pb, "_identify_one", crash_at_ep2)
    with pytest.raises(_Crash):
        pb.run_extract_batch(project=project)
    assert pb.load_batch_state(project).videos["ep3"].wipe_at_start == 1
    monkeypatch.setattr(pb, "_identify_one", real_identify_one)
    state = pb.run_extract_batch(project=project, resume=True)
    assert state.videos["ep3"].identify == "done"
    assert not (project.kept_dir / "ep3__s0_t7_f7.png").exists()  # consented wipe


def test_video_gaining_frames_after_click_is_left_out(project, file_level):
    from neme_anima.output import OutputWriter

    # At click time ep2 had nothing to wipe; by the time the queued batch
    # runs, a single-video Extract has finished and written frames.
    consent = {"ep1": 0, "ep2": 0, "ep3": 0}
    OutputWriter(project=project, video_stem="ep2").write_kept_image(
        _record("ep2", 9), np.zeros((16, 16, 3), np.uint8),
    )
    state = pb.run_extract_batch(project=project, consented_wipe=consent)
    assert state.complete
    assert state.videos["ep2"].scan == "failed"
    assert "left out" in state.videos["ep2"].error
    assert (project.kept_dir / "ep2__s0_t9_f9.png").exists()
    assert state.videos["ep1"].identify == "done"


def test_consented_wipe_proceeds_on_fresh_start(project, file_level):
    from neme_anima.output import OutputWriter

    OutputWriter(project=project, video_stem="ep2").write_kept_image(
        _record("ep2", 9), np.zeros((16, 16, 3), np.uint8),
    )
    state = pb.run_extract_batch(
        project=project, consented_wipe={"ep1": 0, "ep2": 1, "ep3": 0},
    )
    assert state.videos["ep2"].identify == "done"
    assert not (project.kept_dir / "ep2__s0_t9_f9.png").exists()


def test_discard_batch_state(project, calls):
    assert pb.discard_batch_state(project) is False
    pb.save_batch_state(project, pb.new_batch_state(project, [0]))
    assert pb.discard_batch_state(project) is True
    assert pb.load_batch_state(project) is None


# ---------------- tag-stage resume (real files, stub tagger) ----------------


def test_tag_stage_skip_already_tagged(tmp_path: Path, monkeypatch):
    from neme_anima import pipeline
    from neme_anima.config import Thresholds

    p = Project.create(tmp_path / "proj", name="proj")
    for i in range(3):
        _png(p.kept_dir / f"ep1__s0_t{i}_f{i}.png", seed=i)
    (p.kept_dir / "ep1__s0_t0_f0.txt").write_text("already, tagged")
    (p.kept_dir / "ep1__s0_t1_f1.txt").write_text("")  # identify's placeholder

    tagged: list[str] = []

    class _FakeTagger:
        def __init__(self, cfg):
            pass

        def tag(self, arr):
            tagged.append("x")
            return type("R", (), {"text": "new, tags"})()

    monkeypatch.setattr(pipeline, "Tagger", _FakeTagger)
    pipeline._run_tag_stage(
        project=p, video_stem="ep1", thresholds=Thresholds(),
        progress=PipelineProgress(), pause=False, skip_already_tagged=True,
    )
    assert len(tagged) == 2
    assert (p.kept_dir / "ep1__s0_t0_f0.txt").read_text() == "already, tagged"
    assert (p.kept_dir / "ep1__s0_t1_f1.txt").read_text().startswith("new, tags")
    assert not list(p.kept_dir.glob("*.tmp"))


# ---------------- real models, two videos ----------------


def _synth_video(path: Path, colour: tuple[int, int, int]) -> Path:
    import cv2

    h, w, fps = 240, 320, 24
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    base = np.full((h, w, 3), colour, dtype=np.uint8)
    for i in range(24):
        f = base.copy()
        cv2.rectangle(f, (10 + i * 4, 80), (50 + i * 4, 160), (255, 255, 255), -1)
        writer.write(f)
    writer.release()
    return path


@pytest.mark.gpu
def test_real_batch_two_videos(tmp_path: Path):
    p = Project.create(tmp_path / "proj", name="proj")
    p.add_ref(_png(tmp_path / "ref.png"))
    p.add_source(_synth_video(tmp_path / "a.mp4", (200, 60, 30)))
    p.add_source(_synth_video(tmp_path / "b.mp4", (30, 60, 200)))
    p.pause_before_tag = False
    p.save()

    state = pb.run_extract_batch(project=p)
    assert state.complete, state
    for stem in ("a", "b"):
        assert state.videos[stem].scan == "done"
        assert state.videos[stem].identify == "done"
        assert state.videos[stem].tag == "done"
        assert (p.cache_dir_for(stem) / "tracklets.parquet").is_file()
        assert (p.cache_dir_for(stem) / "extraction_meta.json").is_file()

    # A second batch reuses both detection caches.
    state2 = pb.run_extract_batch(project=p)
    assert all(v.scan == "skipped" for v in state2.videos.values())


# ---------------- cross-video dedup ----------------


def _enable_cross_video(project: Project) -> None:
    project.thresholds_overrides = {"dedup": {"cross_video": True}}
    project.save()


def test_cross_video_pass_runs_once_after_identify(project, calls, monkeypatch):
    from neme_anima import dedup
    from neme_anima.dedup import CrossDedupReport

    _enable_cross_video(project)
    seen = []

    def fake(*, project, cfg, targets, progress, stage, **_kw):
        assert all(v == {"default"} for v in targets.values())
        calls.append(("cross", ",".join(sorted(targets))))
        seen.append(stage)
        return CrossDedupReport(inspected=6, groups=(), removed=1,
                                removed_by_stem={"ep2": 1}, threshold=cfg.distance_threshold)

    monkeypatch.setattr(dedup, "dedup_across_videos", fake)
    progress = _RecordingProgress()
    state = pb.run_extract_batch(project=project, progress=progress)
    order = [c for c in calls if c[0] in ("identify", "cross", "release")]
    assert order[:5] == [
        ("release", ""), ("identify", "ep1"), ("identify", "ep2"), ("identify", "ep3"),
        ("cross", "ep1,ep2,ep3"),
    ]
    assert seen == ["identify"]
    assert state.videos["ep2"].kept == 1 and state.videos["ep2"].rejected == 2
    assert progress.finished["kept"] == 5


def test_cross_video_pass_is_off_by_default(project, calls, monkeypatch):
    from neme_anima import dedup

    monkeypatch.setattr(dedup, "dedup_across_videos",
                        lambda **kw: pytest.fail("should not run"))
    pb.run_extract_batch(project=project, progress=_RecordingProgress())


def test_stop_before_cross_pass_keeps_it_for_resume(project, calls, monkeypatch):
    from neme_anima import dedup
    from neme_anima.dedup import CrossDedupReport

    _enable_cross_video(project)
    ran = []
    monkeypatch.setattr(dedup, "dedup_across_videos", lambda **kw: ran.append(1) or (
        CrossDedupReport(0, (), 0, {}, 0.02)))
    stop_after = {"n": 0}

    def should_stop():
        # Let the three identify steps finish, then ask to stop.
        return sum(1 for c in calls if c[0] == "identify") == 3 and stop_after.update(n=1) is None

    pb.run_extract_batch(project=project, progress=_RecordingProgress(), should_stop=should_stop)
    assert ran == [] and pb.load_batch_state(project).phase == "identify"
    pb.run_extract_batch(project=project, progress=_RecordingProgress(), resume=True)
    assert ran == [1] and pb.load_batch_state(project).phase == "done"
