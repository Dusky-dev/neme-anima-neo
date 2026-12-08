"""Stage-major batch extraction with crash recovery.

``run_extract`` processes one video end-to-end, so extracting N videos loads
YOLO, CCIP and WD14 N times each and keeps several of them resident at once.
On a 12 GB card that is both slow and the main source of OOMs. The batch
runner turns the loop inside out:

  1. **scan**     — scenes → detect → track for every video (YOLO only).
  2. **identify** — scoped wipe → identify/select/crop → dedup for every
                    video (CCIP only).
  3. *pause gate* — one ``pause_before_tag`` review for the whole batch.
  4. **tag**      — WD14 (+ optional LLM) for every video.

Models are released between phases, so only one model family is on the GPU
at a time.

Recovery: progress is persisted per ``(video, phase)`` in
``<project>/output/batch_state.json`` (atomic tmp+rename after every step),
so a crash, kill or power cut resumes where it left off:

  * scan:     a video counts as scanned iff its detection cache reads
              ``current`` — the cache stamp is written last and dropped before
              a rescan, so a torn scan is never mistaken for a finished one.
  * identify: marked done only after dedup finished. A video that died
              half-way is redone (its partial frames are wiped again — they
              were never reviewed). A finished video is NEVER redone, because
              its frames may already have been curated at the pause gate. A
              video the batch never reached is left out on resume if its kept
              frames changed since the batch started (e.g. it was extracted
              and curated on its own in the meantime).
  * gate:     ``awaiting_tag`` is persisted, so a server restart while parked
              at the gate comes back to the gate rather than re-identifying.
  * tag:      per-frame — frames whose sidecar already has content are
              skipped on resume.

A video that fails (bad file, no refs, ...) is recorded as failed and the
batch moves on; one broken file never sinks a 20-episode run.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from neme_anima.extraction_cache import cache_state
from neme_anima.pipeline_progress import NULL_PROGRESS, PipelineProgress
from neme_anima.storage.project import Project

BATCH_STATE_VERSION = 1

Phase = Literal["scan", "identify", "awaiting_tag", "tag", "done"]
StepStatus = Literal["pending", "done", "skipped", "failed"]

BATCH_STAGES: list[tuple[str, str]] = [
    ("setup", "Setup"),
    ("scan", "Detect · track (all videos)"),
    ("identify", "Identify · select · dedup (all videos)"),
    ("tag", "Tagging (all videos)"),
]


@dataclass
class VideoState:
    scan: StepStatus = "pending"
    identify: StepStatus = "pending"
    tag: StepStatus = "pending"
    # Set (and persisted) right before the identify step wipes this video's
    # frames. On resume, only a video with this marker may be re-identified
    # without asking: its partial output was never reviewed. A video whose
    # identify never started may have been curated by hand since the crash.
    identify_started: bool = False
    # Kept frames the identify step would replace, counted when the batch was
    # created (i.e. what the user agreed to). On resume a different count
    # means the video was touched since, so it is left out rather than wiped.
    wipe_at_start: int = 0
    error: str | None = None
    kept: int | None = None
    rejected: int | None = None

    @property
    def failed(self) -> bool:
        return "failed" in (self.scan, self.identify, self.tag)


@dataclass
class BatchState:
    batch_id: str
    created_at: str
    # Ordered list of video stems in the batch. Stems (not source indices)
    # are the key because indices shift when a source is removed.
    stems: list[str]
    phase: Phase = "scan"
    videos: dict[str, VideoState] = field(default_factory=dict)
    version: int = BATCH_STATE_VERSION
    updated_at: str = ""

    @property
    def complete(self) -> bool:
        return self.phase == "done"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> BatchState:
        videos = {
            str(stem): VideoState(**{
                k: v for k, v in (vs or {}).items()
                if k in VideoState.__dataclass_fields__
            })
            for stem, vs in (raw.get("videos") or {}).items()
        }
        return cls(
            batch_id=str(raw["batch_id"]),
            created_at=str(raw.get("created_at") or ""),
            stems=[str(s) for s in raw.get("stems") or []],
            phase=raw.get("phase", "scan"),
            videos=videos,
            version=int(raw.get("version", 0)),
            updated_at=str(raw.get("updated_at") or ""),
        )


def batch_state_path(project: Project) -> Path:
    return project.root / "output" / "batch_state.json"


def load_batch_state(project: Project) -> BatchState | None:
    """Return the persisted batch state, or None when there is none (or it is
    unreadable / from an incompatible schema — treated as no batch)."""
    path = batch_state_path(project)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        state = BatchState.from_dict(raw)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if state.version != BATCH_STATE_VERSION:
        return None
    return state


def save_batch_state(project: Project, state: BatchState) -> None:
    state.updated_at = datetime.now(UTC).isoformat()
    path = batch_state_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(path)


def new_batch_state(project: Project, source_indices: Sequence[int]) -> BatchState:
    seen: set[str] = set()
    stems: list[str] = []
    for idx in source_indices:
        if idx < 0 or idx >= len(project.sources):
            raise IndexError(f"source index out of range: {idx}")
        stem = project.video_stem(idx)
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    if not stems:
        raise ValueError("batch has no videos")
    return BatchState(
        batch_id=secrets.token_hex(6),
        created_at=datetime.now(UTC).isoformat(),
        stems=stems,
        videos={s: VideoState() for s in stems},
    )


def batch_summary(state: BatchState) -> dict:
    """Compact view for the API / UI."""
    failed = {s: v.error or "failed" for s, v in state.videos.items() if v.failed}
    return {
        "batch_id": state.batch_id,
        "created_at": state.created_at,
        "updated_at": state.updated_at,
        "phase": state.phase,
        "complete": state.complete,
        "stems": state.stems,
        "videos": {s: asdict(v) for s, v in state.videos.items()},
        "failed": failed,
        # "skipped" scans (detection cache already current) count as scanned.
        "counts": {
            step: sum(
                1 for v in state.videos.values()
                if getattr(v, step) in ("done", "skipped")
            )
            for step in ("scan", "identify", "tag")
        },
    }


class _VideoScopedProgress(PipelineProgress):
    """Forwards the per-video pipeline helpers' stage chatter into the batch
    job's single phase row as ``"[i/n] stem · <inner message>"`` messages.

    The inner helpers emit their own stage keys (scenes / detect / track /
    identify / dedup / tag); the batch UI only has one row per phase, so
    starts / advances / dones collapse into message updates on ``outer_key``.
    """

    def __init__(self, outer: PipelineProgress, outer_key: str, label: str) -> None:
        self._outer = outer
        self._key = outer_key
        self._label = label
        self._totals: dict[str, int] = {}
        self._current: dict[str, int] = {}
        self._labels: dict[str, str] = {}

    def _emit(self, inner_key: str, message: str = "") -> None:
        label = self._labels.get(inner_key, inner_key)
        total = self._totals.get(inner_key, 0)
        count = f" {self._current.get(inner_key, 0):,}/{total:,}" if total else ""
        tail = f" — {message}" if message else ""
        self._outer.stage_message(self._key, f"{self._label} · {label}{count}{tail}")

    def stage_start(self, key: str, label: str, *, total: int = 0, message: str = "") -> None:
        self._labels[key] = label
        self._totals[key] = total
        self._current[key] = 0
        self._emit(key, message)

    def stage_advance(self, key: str, n: int = 1) -> None:
        self._current[key] = self._current.get(key, 0) + n
        total = self._totals.get(key, 0)
        # Throttle: the broadcaster coalesces too, but formatting a message
        # per detected frame is wasted work on long videos.
        if not total or self._current[key] in (1, total) or self._current[key] % 25 == 0:
            self._emit(key)

    def stage_message(self, key: str, message: str) -> None:
        self._emit(key, message)

    def stage_done(self, key: str, *, message: str = "") -> None:
        self._emit(key, message or "done")

    def stage_fail(self, key: str, error: str) -> None:
        self._emit(key, f"failed: {error}")

    def wait_for_resume(self, *, message: str = "") -> None:  # pragma: no cover
        # The per-video helpers are always called with pause=False in batch
        # mode; the batch owns the single gate.
        return None


def run_extract_batch(
    *,
    project: Project,
    source_indices: Sequence[int] | None = None,
    resume: bool = False,
    progress: PipelineProgress | None = None,
    should_stop: Callable[[], bool] | None = None,
    release_models: bool = True,
    consented_wipe: dict[str, int] | None = None,
) -> BatchState:
    """Run (or resume) a stage-major batch extraction. Returns the final state.

    ``source_indices`` = the videos to process (default: every source). With
    ``resume=True`` the persisted batch is continued instead and
    ``source_indices`` is ignored; it is an error if there is nothing to
    resume. ``should_stop`` is polled between videos and phases — when it
    returns True the batch saves its state and returns early (resumable).

    ``consented_wipe`` maps video stem → kept frames the user agreed to have
    replaced, counted when they clicked (the server takes it in the POST
    handler, not when the queued job starts). A video whose wipeable count no
    longer matches — e.g. an individual Extract that was still running when
    the batch was queued finished and got curated — is left out instead of
    wiped. ``None`` (CLI) skips the check on a fresh start, like plain
    ``project extract``.
    """
    progress = progress or NULL_PROGRESS
    stop = should_stop or (lambda: False)
    try:
        return _run_batch_inner(
            project=project, source_indices=source_indices, resume=resume,
            progress=progress, stop=stop, release_models=release_models,
            consented_wipe=consented_wipe,
        )
    except Exception as exc:
        progress.stage_fail("setup", f"{type(exc).__name__}: {exc}")
        raise


def _run_batch_inner(
    *, project: Project, source_indices: Sequence[int] | None, resume: bool,
    progress: PipelineProgress, stop: Callable[[], bool], release_models: bool,
    consented_wipe: dict[str, int] | None = None,
) -> BatchState:
    from neme_anima.pipeline import (
        _maybe_delete_rejected_for_stem,
        _no_refs_reason,
        _preserve_set_from_refs_by_slug,
        _refs_by_character,
        _release_pipeline_models,
        _resolve_thresholds,
        console,
    )

    progress.stage_start("setup", "Setup", message="Preparing batch")
    if resume:
        state = load_batch_state(project)
        if state is None:
            raise ValueError("no interrupted batch to resume for this project")
        if state.complete:
            raise ValueError("the last batch already finished — nothing to resume")
    else:
        indices = (
            list(range(len(project.sources)))
            if source_indices is None else list(source_indices)
        )
        state = new_batch_state(project, indices)
        for idx in indices:
            stem = project.video_stem(idx)
            state.videos[stem].wipe_at_start = (
                int(consented_wipe.get(stem, 0)) if consented_wipe is not None
                else _kept_frames_to_wipe(project, idx, stem)
            )
    check_consent = resume or consented_wipe is not None
    thresholds = _resolve_thresholds(project)

    # Resolve stems → current source indices. A source removed since the
    # batch was created is marked failed rather than crashing the resume.
    stem_to_idx: dict[str, int] = {}
    for i in range(len(project.sources)):
        stem_to_idx.setdefault(project.video_stem(i), i)

    def fail(stem: str, step: str, error: str) -> None:
        vs = state.videos[stem]
        if getattr(vs, step) == "done":  # never demote finished work
            return
        setattr(vs, step, "failed")
        vs.error = error
        console.print(f"[red]batch: {stem}: {step} failed: {error}[/red]")

    def next_step(vs: VideoState) -> str | None:
        if vs.scan not in ("done", "skipped"):
            return "scan"
        if vs.identify != "done":
            return "identify"
        if vs.tag != "done":
            return "tag"
        return None

    # Pre-validate before any GPU work, checking only what each video's
    # remaining steps need: scan + identify need the video file and refs;
    # tagging works from the kept frames alone, so an identified video still
    # gets tagged even if its video file has since moved.
    for stem in state.stems:
        vs = state.videos.setdefault(stem, VideoState())
        step = next_step(vs)
        if vs.failed or step in (None, "tag"):
            continue
        idx = stem_to_idx.get(stem)
        if idx is None:
            fail(stem, step, "source no longer in project")
            continue
        if not Path(project.sources[idx].path).exists():
            fail(stem, step, f"source missing: {project.sources[idx].path}")
            continue
        if not any(_refs_by_character(project, idx).values()):
            fail(stem, step, "no character has effective references for this "
                 f"source: {_no_refs_reason(project, idx)}")
            continue
        # Consent check: a video whose identify never started may have been
        # extracted and curated on its own since the user agreed to this
        # batch (after a crash, or by a single-video job that was still
        # running when the batch was queued). Never wipe more than they
        # agreed to — leave it out and say why.
        if check_consent and step in ("scan", "identify") and not vs.identify_started:
            wipeable = _kept_frames_to_wipe(project, idx, stem)
            if wipeable and wipeable != vs.wipe_at_start:
                fail(
                    stem, step,
                    f"left out: has {wipeable} kept frame(s) that processing "
                    "would replace — run it on its own or start a new batch",
                )
    save_batch_state(project, state)
    n = len(state.stems)
    usable = [s for s in state.stems if not state.videos[s].failed]
    progress.stage_done(
        "setup",
        message=(
            f"{n} video{'s' if n != 1 else ''}"
            + (f" · resuming at {state.phase}" if resume else "")
            + (f" · {n - len(usable)} unusable" if len(usable) != n else "")
        ),
    )

    def label(stem: str) -> str:
        return f"[{state.stems.index(stem) + 1}/{n}] {stem}"

    def release_between_phases() -> None:
        # Unconditional: the next phase loads a different model family, and
        # keeping the previous one resident is exactly what batch mode is
        # for avoiding. Only the final release honours ``release_models``
        # (the queue skips it when another job for this project is next).
        _release_pipeline_models()

    def stopped() -> bool:
        if stop():
            save_batch_state(project, state)
            console.print("[yellow]batch: stop requested — state saved, resumable[/yellow]")
            return True
        return False

    try:
        # ---------------- phase 1: scan (YOLO) ----------------
        if state.phase == "scan":
            todo = [s for s in state.stems if not state.videos[s].failed]
            progress.stage_start("scan", "Detect · track (all videos)", total=len(todo))
            for stem in todo:
                if stopped():
                    return state
                vs = state.videos[stem]
                idx = stem_to_idx[stem]
                if cache_state(
                    project=project, video_stem=stem, current_thresholds=thresholds,
                ) == "current":
                    # Fresh detection cache (earlier extract, or this batch
                    # before a crash) — nothing to redo.
                    if vs.scan != "done":
                        vs.scan = "skipped" if vs.scan == "pending" else vs.scan
                    progress.stage_advance("scan")
                    progress.stage_message("scan", f"{label(stem)} · cached")
                    save_batch_state(project, state)
                    continue
                try:
                    _scan_one(project, idx, stem, thresholds,
                              _VideoScopedProgress(progress, "scan", label(stem)))
                    vs.scan = "done"
                except Exception as exc:  # noqa: BLE001 — record + continue
                    fail(stem, "scan", f"{type(exc).__name__}: {exc}")
                save_batch_state(project, state)
                progress.stage_advance("scan")
            done = sum(1 for s in todo if state.videos[s].scan in ("done", "skipped"))
            progress.stage_done("scan", message=f"{done}/{len(todo)} videos scanned or cached")
            state.phase = "identify"
            save_batch_state(project, state)
            release_between_phases()
        else:
            progress.stage_done("scan", message="done before resume")

        # ---------------- phase 2: identify + dedup (CCIP) ----------------
        if state.phase == "identify":
            todo = [
                s for s in state.stems
                if not state.videos[s].failed and state.videos[s].identify != "done"
            ]
            progress.stage_start(
                "identify", "Identify · select · dedup (all videos)", total=len(todo),
            )
            for stem in todo:
                if stopped():
                    return state
                vs = state.videos[stem]
                vs.identify_started = True
                save_batch_state(project, state)
                try:
                    kept, rejected = _identify_one(
                        project, stem_to_idx[stem], stem, thresholds,
                        _VideoScopedProgress(progress, "identify", label(stem)),
                    )
                    vs.identify = "done"
                    vs.kept, vs.rejected = kept, rejected
                except Exception as exc:  # noqa: BLE001
                    fail(stem, "identify", f"{type(exc).__name__}: {exc}")
                save_batch_state(project, state)
                progress.stage_advance("identify")
            ok = [s for s in state.stems if state.videos[s].identify == "done"]
            if ok and thresholds.dedup.cross_video:
                # One pass over every video this batch produced; other
                # videos' frames are protected. Idempotent, and the phase only
                # advances after it, so a stop or crash here reruns it on resume.
                if stopped():
                    return state
                from neme_anima.dedup import dedup_across_videos
                from neme_anima.pipeline import _refs_by_character

                # Per video, only the characters its scoped wipe regenerated.
                targets = {
                    s: {slug for slug, refs in
                        _refs_by_character(project, stem_to_idx[s]).items() if refs}
                    for s in ok if s in stem_to_idx
                }
                cross = dedup_across_videos(
                    project=project, cfg=thresholds.dedup, targets=targets,
                    progress=progress, stage="identify",
                )
                for stem, n in cross.removed_by_stem.items():
                    vs = state.videos[stem]
                    vs.kept = (vs.kept or 0) - n
                    vs.rejected = (vs.rejected or 0) + n
                save_batch_state(project, state)
            total_kept = sum(state.videos[s].kept or 0 for s in ok)
            progress.stage_done(
                "identify",
                message=f"{len(ok)} video{'s' if len(ok) != 1 else ''} · kept {total_kept}",
            )
            state.phase = "awaiting_tag" if project.pause_before_tag else "tag"
            save_batch_state(project, state)
            release_between_phases()
        else:
            progress.stage_done("identify", message="done before resume")

        # ---------------- gate ----------------
        if state.phase == "awaiting_tag":
            if stopped():
                return state
            progress.wait_for_resume(
                message="Review kept frames for all videos, then resume to tag",
            )
            if stopped():
                return state
            state.phase = "tag"
            save_batch_state(project, state)

        # ---------------- phase 3: tag (WD14) ----------------
        if state.phase == "tag":
            from neme_anima.pipeline import _run_tag_stage

            todo = [
                s for s in state.stems
                if state.videos[s].identify == "done" and state.videos[s].tag != "done"
            ]
            progress.stage_start("tag", "Tagging (all videos)", total=len(todo))
            for stem in todo:
                if stopped():
                    return state
                vs = state.videos[stem]
                idx = stem_to_idx.get(stem)
                try:
                    # A source removed after identify can still be tagged;
                    # without its refs there's no preserve set, but resume
                    # only tags untagged sidecars, so curated tags survive.
                    preserve = (
                        _preserve_set_from_refs_by_slug(
                            project, _refs_by_character(project, idx),
                        )
                        if idx is not None else None
                    )
                    _run_tag_stage(
                        project=project, video_stem=stem, thresholds=thresholds,
                        progress=_VideoScopedProgress(progress, "tag", label(stem)),
                        pause=False, preserve_owned_by=preserve,
                        skip_already_tagged=True,
                    )
                    _maybe_delete_rejected_for_stem(project, stem)
                    vs.tag = "done"
                except Exception as exc:  # noqa: BLE001
                    fail(stem, "tag", f"{type(exc).__name__}: {exc}")
                save_batch_state(project, state)
                progress.stage_advance("tag")
            tagged = sum(1 for s in state.stems if state.videos[s].tag == "done")
            progress.stage_done("tag", message=f"{tagged} video{'s' if tagged != 1 else ''} tagged")
            state.phase = "done"
            save_batch_state(project, state)

        failed = [s for s in state.stems if state.videos[s].failed]
        progress.finish({
            "kept": sum(v.kept or 0 for v in state.videos.values()),
            "rejected": sum(v.rejected or 0 for v in state.videos.values()),
            "videos": n,
            "failed": len(failed),
        })
        console.rule(
            f"[bold green]batch done[/bold green] — {n - len(failed)}/{n} videos ok"
        )
        return state
    finally:
        if release_models:
            _release_pipeline_models()


def _kept_frames_to_wipe(project: Project, source_idx: int, stem: str) -> int:
    """Kept frames (originals, not crop derivatives) that an identify run on
    this video would delete — the same count the wipe-preview modal shows."""
    from neme_anima.pipeline import (
        _kept_frame_owners,
        _preserve_set_from_refs_by_slug,
        _refs_by_character,
    )
    from neme_anima.storage.project import CROP_SUFFIX

    if not project.kept_dir.exists():
        return 0
    preserve = _preserve_set_from_refs_by_slug(
        project, _refs_by_character(project, source_idx),
    )
    owners = _kept_frame_owners(project, stem)
    prefix = f"{stem}__"
    n = 0
    for f in project.kept_dir.iterdir():
        if (
            f.is_file() and f.suffix == ".png" and f.name.startswith(prefix)
            and not f.stem.endswith(CROP_SUFFIX)
        ):
            owner = owners.get(f.stem)
            if owner is not None and owner not in preserve:
                n += 1
    return n


def discard_batch_state(project: Project) -> bool:
    """Forget the saved batch (frames already written stay). Returns True if
    there was one."""
    path = batch_state_path(project)
    if path.is_file():
        path.unlink()
        return True
    return False


def _scan_one(
    project: Project, source_idx: int, stem: str, thresholds, progress: PipelineProgress,
) -> None:
    from neme_anima.output import OutputWriter
    from neme_anima.pages import open_source
    from neme_anima.pipeline import _scan_video

    source = project.sources[source_idx]
    vid = open_source(source.path)
    writer = OutputWriter(project=project, video_stem=stem)
    _scan_video(
        project=project, source=source, video_stem=stem, vid=vid,
        thresholds=thresholds, writer=writer, progress=progress,
    )


def _identify_one(
    project: Project, source_idx: int, stem: str, thresholds, progress: PipelineProgress,
) -> tuple[int, int]:
    """Re-process one video from its detection cache, minus tagging.

    Same scoped-wipe contract as Extract / Re-process: only frames owned by
    characters active for this video are wiped; everything else survives.
    """
    from neme_anima.dedup import dedup_kept_for_video
    from neme_anima.output import OutputWriter
    from neme_anima.pages import open_source
    from neme_anima.pipeline import (
        _identify_and_save,
        _preserve_set_from_refs_by_slug,
        _refs_by_character,
        _wipe_outputs_for_stem,
    )

    refs_by_slug = _refs_by_character(project, source_idx)
    if not any(refs_by_slug.values()):
        raise ValueError("no character has effective references for this video")
    writer = OutputWriter(project=project, video_stem=stem)
    tracklets = writer.read_tracklets()
    vid = open_source(project.sources[source_idx].path)
    preserve = _preserve_set_from_refs_by_slug(project, refs_by_slug)
    _wipe_outputs_for_stem(project, stem, preserve_owned_by=preserve)
    kept, rejected = _identify_and_save(
        project=project, video_stem=stem, vid=vid, tracklets=tracklets,
        refs_by_slug=refs_by_slug, thresholds=thresholds,
        writer=writer, progress=progress,
    )
    # cross_video=False: the batch runs one cross-video pass over all its
    # videos once every one of them is identified (see phase 2).
    report = dedup_kept_for_video(
        project=project, video_stem=stem, cfg=thresholds.dedup, progress=progress,
        cross_video=False,
    )
    return kept - report.removed, rejected + report.removed


__all__ = [
    "BATCH_STAGES",
    "BatchState",
    "VideoState",
    "batch_state_path",
    "batch_summary",
    "discard_batch_state",
    "load_batch_state",
    "new_batch_state",
    "run_extract_batch",
    "save_batch_state",
]
