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
