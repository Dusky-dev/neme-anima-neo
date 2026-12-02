"""Cross-tracklet perceptual deduplication of kept crops.

The in-tracklet ``frame_select`` already enforces a minimum frame gap so picks
inside a single tracklet aren't on top of each other. Near-duplicates that
leak past that pass come from elsewhere: OP/ED scenes repeated across
episodes, near-identical poses across separate shots in the same scene, two
tracklets that happen to land on the same pose. This module catches that
class of duplicate by embedding every kept crop with CCIP — already loaded
for identification, no new model — and moving the lower-scoring members of
each near-duplicate group to ``rejected/`` so the user can recover them if
the threshold was wrong.

Off by default. Default distance threshold (0.02) is well below the
identification floor (0.15 strict / 0.20 loose), so it only collapses crops
that are essentially the same image — not different poses of the same
character.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neme_anima.config import DedupConfig
from neme_anima.pipeline_progress import NULL_PROGRESS, PipelineProgress
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project


@dataclass(frozen=True)
class DedupReport:
    inspected: int
    groups_found: int  # connected components with size > 1
    removed: int       # number of crops moved/deleted
    threshold: float


def _kept_pngs_for_video(project: Project, video_stem: str) -> list[Path]:
    """List PNGs in the project's kept_dir whose filenames start with the stem.

    The trailing double-underscore separator is what the rest of the pipeline
    uses to scope by video — keep that contract here so a video named
    ``ep01ext`` never picks up crops from ``ep01``.
    """
    if not project.kept_dir.exists():
        return []
    prefix = f"{video_stem}__"
    return sorted(
        p for p in project.kept_dir.iterdir()
        if p.is_file() and p.suffix == ".png" and p.name.startswith(prefix)
    )


def _scores_by_filename(project: Project, video_stem: str) -> dict[str, float]:
    """Return ``{filename_stem: score}`` for kept frames in this video.

    The metadata log is append-only, so a re-run leaves stale rows. Take the
    *last* row per filename — the freshest. ``filename`` in the record has no
    extension; the keys here match ``Path.stem`` of the PNGs.
    """
    log = MetadataLog(project.metadata_path)
    out: dict[str, float] = {}
    for rec in log.iter_records(video_stem=video_stem):
        if rec.kept:
            out[rec.filename] = rec.score
    return out


def find_duplicate_groups(
    pairwise_distances: np.ndarray,
    threshold: float,
    *,
    frame_indices: list[int] | None = None,
    lookback_frames: int = 0,
) -> list[list[int]]:
    """Return connected components in the threshold graph.

    Edge between i and j if ``distances[i,j] < threshold`` AND (when
    ``lookback_frames > 0``) ``|frame_indices[i] - frame_indices[j]|
    <= lookback_frames``. The frame-window restriction is what makes
    dedup *local*: visually similar but temporally distant shots stay
    distinct. ``lookback_frames=0`` disables the restriction (legacy
    behaviour, useful for very short clips or tests).

    Each returned group is the list of indices in one component
    (singletons included). The distance threshold is strict-less-than
    so an exact identical pair (distance 0) always merges; equal-to-
    threshold does not, which makes 0.0 a safe sentinel.

    Pure function — no I/O — so the caller can unit-test it without
    loading CCIP.
    """
    n = pairwise_distances.shape[0]
    if n == 0:
        return []
    if lookback_frames > 0 and frame_indices is None:
        raise ValueError(
            "lookback_frames > 0 requires frame_indices to be provided"
        )
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Upper triangle only — distance matrix is symmetric.
    iu, ju = np.triu_indices(n, k=1)
    edges = pairwise_distances[iu, ju] < threshold
    if lookback_frames > 0:
        fi = np.asarray(frame_indices)
        within_window = np.abs(fi[iu] - fi[ju]) <= lookback_frames
        edges = edges & within_window
    for i, j, e in zip(iu.tolist(), ju.tolist(), edges.tolist(), strict=True):
        if e:
            union(i, j)

    by_root: dict[int, list[int]] = {}
    for idx in range(n):
        by_root.setdefault(find(idx), []).append(idx)
    return list(by_root.values())


_FRAME_IDX_RE = re.compile(r"_f(\d+)(?:_crop)?$")


def _frame_idx_for_stem(stem: str) -> int:
    """Extract the frame_idx token from an output filename.

    The pipeline-written stems are ``<video_stem>__s<scene>_t<tracklet>_f<frame>``
    (with an optional ``_crop`` suffix on derivatives). When the suffix is
    missing — anomalous file or future schema drift — fall back to 0 so the
    caller can still process the file; with lookback_frames active that
    just means it only dedups against frames also at frame_idx 0, which
    is effectively isolated.
    """
    m = _FRAME_IDX_RE.search(stem)
    return int(m.group(1)) if m else 0


def select_keepers(
    groups: list[list[int]], scores: list[float]
) -> tuple[set[int], set[int]]:
    """For each multi-member group, keep the highest-scoring index, drop the rest.

    Singleton groups always keep. Returns ``(keep_indices, drop_indices)``.
    Score ties resolve to the lowest index — deterministic and easy to test.
    """
    keep: set[int] = set()
    drop: set[int] = set()
    for group in groups:
        if len(group) == 1:
            keep.add(group[0])
            continue
        winner = max(group, key=lambda i: (scores[i], -i))
        keep.add(winner)
        for i in group:
            if i != winner:
                drop.add(i)
    return keep, drop


def _move_or_delete(
    png: Path, project: Project, *, move_to_rejected: bool
) -> None:
    """Move ``png`` (and its sidecar ``.txt`` if present) to rejected/, or delete.

    Frame-derivative files (``<stem>_crop.png``, ``<stem>.crop.json``) live
    next to the original under ``kept_dir``; tear them down too, otherwise
    re-crop derivatives outlive their parent in the dataset and the trainer
    picks up a crop with no caption.
    """
    txt = png.with_suffix(".txt")
    crop_png = png.with_name(f"{png.stem}_crop.png")
    crop_json = png.with_suffix(".crop.json")

    if move_to_rejected:
        rej = project.rejected_dir
        rej.mkdir(parents=True, exist_ok=True)
        png.replace(rej / png.name)
        if txt.exists():
            txt.replace(rej / txt.name)
        # Crop derivatives are pure outputs of the kept frame and have no
        # value once the parent is rejected — drop them rather than ferrying
        # them across, since the rejected/ folder is for review, not training.
        for p in (crop_png, crop_json):
            if p.exists():
                p.unlink()
    else:
        for p in (png, txt, crop_png, crop_json):
            if p.exists():
                p.unlink()


def dedup_kept_for_video(
    *,
    project: Project,
    video_stem: str,
    cfg: DedupConfig,
    progress: PipelineProgress | None = None,
    cross_video: bool | None = None,
    active_slugs: set[str] | None = None,
) -> DedupReport:
    """Embed kept crops, group locally near-duplicates, demote the losers.

    With ``cross_video`` (default: ``cfg.cross_video``) this video's crops
    are then also compared with every other video's — see
    :func:`dedup_across_videos`. Only this video's frames of
    ``active_slugs`` (the characters this run regenerated; ``None`` = all)
    can lose out. The batch passes ``False`` and runs one pass over all its
    videos at the end.

    Always runs. ``cfg.lookback_frames`` restricts duplicate-eligibility
    to crops whose ``frame_idx`` differs by at most that many frames;
    visually similar shots far apart in time stay distinct. Matches go
    to ``rejected/`` (unless ``cfg.move_to_rejected`` is False) so the
    user can recover them. If CCIP isn't installed (CPU-only dev box),
    the lazy import inside the function keeps the rest of the pipeline
    importable.
    """
    progress = progress or NULL_PROGRESS

    # Sort by frame_idx so the windowed group-finder's distance pairs
    # are always between temporally-ordered indices. The on-disk order
    # from iterdir() is filesystem-dependent and would make the window
    # behaviour non-deterministic.
    pngs = sorted(
        _kept_pngs_for_video(project, video_stem),
        key=lambda p: _frame_idx_for_stem(p.stem),
    )
    if cross_video is None:
        cross_video = cfg.cross_video
    if not pngs:
        progress.stage_start("dedup", "Dedup", message="no kept frames")
        progress.stage_done("dedup", message="0 kept frames")
        return DedupReport(inspected=0, groups_found=0, removed=0, threshold=cfg.distance_threshold)

    progress.stage_start(
        "dedup", "Dedup",
        total=len(pngs),
        message=f"embedding {len(pngs)} crops",
    )

    # Lazy-import CCIP so test environments without the GPU group still load
    # the rest of the package.
    from imgutils.metrics import ccip_batch_differences, ccip_batch_extract_features
    from PIL import Image

    # Process images in chunks so the GPU never sees the full [N, 3, 384, 384]
    # tensor at once. Without this, a video with thousands of kept crops sends
    # gigabytes of preprocessed image data to VRAM in a single ONNX call.
    chunk_size = cfg.embed_batch_size
    feature_chunks: list[np.ndarray] = []
    for chunk_start in range(0, len(pngs), chunk_size):
        chunk_imgs = [
            Image.open(p).convert("RGB")
            for p in pngs[chunk_start:chunk_start + chunk_size]
        ]
        feature_chunks.append(ccip_batch_extract_features(chunk_imgs))
    features = np.concatenate(feature_chunks, axis=0)  # (N, D) on CPU
    progress.stage_advance("dedup", n=len(pngs))
    progress.stage_message("dedup", "computing pairwise distances")

    # Passing numpy arrays skips re-extraction; metric model input is only
    # (N, D) which is small even at N=10 000.
    distances = np.asarray(ccip_batch_differences(list(features)), dtype=np.float64)

    score_map = _scores_by_filename(project, video_stem)
    scores = [score_map.get(p.stem, 0.0) for p in pngs]
    frame_indices = [_frame_idx_for_stem(p.stem) for p in pngs]

    groups = find_duplicate_groups(
        distances,
        threshold=cfg.distance_threshold,
        frame_indices=frame_indices,
        lookback_frames=cfg.lookback_frames,
    )
    multi_groups = [g for g in groups if len(g) > 1]
    _, drop_indices = select_keepers(groups, scores)

    for idx in sorted(drop_indices):
        _move_or_delete(pngs[idx], project, move_to_rejected=cfg.move_to_rejected)

    if drop_indices:
        _append_dedup_metadata(project, video_stem, pngs, drop_indices)

    message = (
        f"{len(drop_indices)} duplicate{'s' if len(drop_indices) != 1 else ''} "
        f"in {len(multi_groups)} group{'s' if len(multi_groups) != 1 else ''}"
    )
    removed, groups_found = len(drop_indices), len(multi_groups)
    if cross_video:
        cross = dedup_across_videos(
            project=project, cfg=cfg, targets={video_stem: active_slugs},
            progress=progress, stage="dedup",
        )
        removed += cross.removed
        groups_found += len(cross.groups)
        message += f" · {cross.removed} across videos"
    progress.stage_done("dedup", message=message)
    return DedupReport(
        inspected=len(pngs),
        groups_found=groups_found,
        removed=removed,
        threshold=cfg.distance_threshold,
    )


def _append_dedup_metadata(
    project: Project, video_stem: str, pngs: list[Path], drop_indices: set[int]
) -> None:
    """Append a ``kept=False`` record per demoted frame so the metadata log
    reflects the dedup pass.

    The log is append-only and ``list_frames`` (server/api/frames.py) uses
    last-write-wins per filename, so appending a fresh record with
    ``kept=False`` flips the frame's view in the UI from kept to rejected
    without any retroactive editing.
    """
    log = MetadataLog(project.metadata_path)
    score_map = _scores_by_filename(project, video_stem)
    # Rebuild the most-recent metadata snapshot for every dropped frame so we
    # preserve bbox/timestamps without re-deriving them. Walk the log once.
    last_by_name: dict[str, FrameRecord] = {}
    for rec in log.iter_records(video_stem=video_stem):
        last_by_name[rec.filename] = rec
    for idx in drop_indices:
        png = pngs[idx]
        prev = last_by_name.get(png.stem)
        if prev is None:
            # No prior metadata to preserve — synthesize a minimal record.
            log.append(FrameRecord(
                filename=png.stem, kept=False, scene_idx=-1, tracklet_id=-1,
                frame_idx=-1, timestamp_seconds=0.0, bbox=(0, 0, 0, 0),
                ccip_distance=0.0, sharpness=0.0, visibility=0.0, aspect=0.0,
                score=score_map.get(png.stem, 0.0), video_stem=video_stem,
            ))
            continue
        log.append(FrameRecord(
            filename=prev.filename, kept=False,
            scene_idx=prev.scene_idx, tracklet_id=prev.tracklet_id,
            frame_idx=prev.frame_idx, timestamp_seconds=prev.timestamp_seconds,
            bbox=prev.bbox, ccip_distance=prev.ccip_distance,
            sharpness=prev.sharpness, visibility=prev.visibility,
            aspect=prev.aspect, score=prev.score, video_stem=prev.video_stem,
            # Carry the owning character through the demotion. Dropping
            # it (the dataclass default of "default") silently relabelled
            # every dedup-rejected frame as belonging to the project's
            # default character even when another character had owned
            # the kept row, so per-character listings of rejected frames
            # mis-attributed dedup losses.
            character_slug=prev.character_slug,
        ))


# ---------------------------------------------------------------------------
# Cross-video dedup
# ---------------------------------------------------------------------------
#
# The per-video pass above never compares two different videos, so the same
# shot repeated across episodes (OP/ED, recaps, flashbacks, reused animation)
# lands in the dataset once per episode. This pass compares kept crops of
# DIFFERENT videos with no time window — the threshold alone decides. Same-
# video pairs are left to the windowed per-video pass.
#
# Safety rules:
# * Only crops of the same character are compared ("duplicate for character"
#   makes intentional identical copies under another character).
# * Only *target* frames can be demoted. An automatic run targets the video
#   it just processed, and only that video's ACTIVE characters (the ones its
#   scoped wipe regenerated); every other frame is protected — it can make a
#   target a duplicate, but always survives. The manual "all videos" scan
#   targets everything and is previewed before anything moves.
# * No chaining: a frame is dropped only if it is itself within the threshold
#   of the frame that's kept (a~b, b~c doesn't drop a and c together).
# * ``_crop.png`` derivatives aren't frames and are skipped.

# ``targets``: ``{video_stem: active character slugs, or None for all}``;
# ``None`` for the whole mapping = every frame of every video.
Targets = dict[str, set[str] | None] | None


@dataclass(frozen=True)
class CrossVideoDrop:
    name: str        # png filename
    distance: float  # CCIP distance to the group's keeper


@dataclass(frozen=True)
class CrossVideoGroup:
    character_slug: str
    keeper: str                       # png filename that stays
    drops: tuple[CrossVideoDrop, ...]

    @property
    def max_distance(self) -> float:
        return max((d.distance for d in self.drops), default=0.0)


@dataclass(frozen=True)
class CrossDedupReport:
    inspected: int
    groups: tuple[CrossVideoGroup, ...]
    removed: int                   # files actually moved (0 on a dry run)
    removed_by_stem: dict[str, int]
    threshold: float

    @property
    def drop_count(self) -> int:
        return sum(len(g.drops) for g in self.groups)


FEATURE_CACHE_NAME = "ccip_kept_features.npz"
_DEFAULT_BLOCK = 256


def has_crop(png: Path) -> bool:
    """Whether a kept frame has a hand-made crop. Demoting the frame deletes
    the crop (see :func:`_move_or_delete`), so such frames are kept first."""
    return (png.with_name(f"{png.stem}_crop.png").exists()
            or png.with_suffix(".crop.json").exists())


def _source_stems(project: Project) -> list[str]:
    """Video stems, longest first (so ``ep01ext`` wins over ``ep01``)."""
    return sorted((project.video_stem(i) for i in range(len(project.sources))),
                  key=len, reverse=True)


def _stem_for(name: str, stems: list[str]) -> str | None:
    """Video stem of an output filename (longest matching ``<stem>__``)."""
    for s in stems:
        if name.startswith(f"{s}__"):
            return s
    return None


def _last_records(project: Project) -> dict[str, FrameRecord]:
    """Last metadata row per filename (the log is append-only)."""
    out: dict[str, FrameRecord] = {}
    for rec in MetadataLog(project.metadata_path).iter_records():
        out[rec.filename] = rec
    return out


def _feature_cache_path(project: Project) -> Path:
    return project.root / "output" / "cache" / FEATURE_CACHE_NAME


def _file_key(p: Path) -> tuple[int, int]:
    st = p.stat()
    return st.st_mtime_ns, st.st_size


def _embed_with_cache(
    project: Project,
    pngs: list[Path],
    *,
    batch_size: int,
    extract: Callable[..., Any] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """CCIP features for ``pngs``, reusing ``ccip_kept_features.npz``.

    Keyed by filename + mtime + size, so an edited/re-cropped file is
    re-embedded. The cache is rewritten with exactly the current set, so it
    never grows past the project's kept frames.
    """
    if extract is None:
        from imgutils.metrics import ccip_batch_extract_features
        from PIL import Image

        def extract(paths: list[Path]) -> np.ndarray:
            return np.asarray(ccip_batch_extract_features(
                [Image.open(p).convert("RGB") for p in paths]))

    cache_path = _feature_cache_path(project)
    cached: dict[tuple[str, int, int], np.ndarray] = {}
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            for name, mt, sz, feat in zip(
                z["names"], z["mtimes"], z["sizes"], z["feats"], strict=True,
            ):
                cached[(str(name), int(mt), int(sz))] = feat
    except (OSError, KeyError, ValueError):
        cached = {}

    keys = [(p.name, *_file_key(p)) for p in pngs]
    feats: list[np.ndarray | None] = [cached.get(k) for k in keys]
    missing = [i for i, f in enumerate(feats) if f is None]
    for start in range(0, len(missing), batch_size):
        chunk = missing[start:start + batch_size]
        out = extract([pngs[i] for i in chunk])
        for i, f in zip(chunk, out, strict=True):
            feats[i] = np.asarray(f, dtype=np.float32)
        if on_progress:
            on_progress(min(start + batch_size, len(missing)), len(missing))
    if not pngs:
        return np.zeros((0, 0), dtype=np.float32)
    arr = np.stack(feats).astype(np.float32)  # type: ignore[arg-type]

    if missing or len(cached) != len(keys):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(
                fh,
                names=np.array([k[0] for k in keys]),
                mtimes=np.array([k[1] for k in keys], dtype=np.int64),
                sizes=np.array([k[2] for k in keys], dtype=np.int64),
                feats=arr,
            )
        tmp.replace(cache_path)
    return arr


def _ccip_distances(feats: list[np.ndarray]) -> np.ndarray:
    from imgutils.metrics import ccip_batch_differences

    return np.asarray(ccip_batch_differences(feats), dtype=np.float64)


def cross_video_edges(
    features: np.ndarray,
    video_of: list[str],
    is_target: list[bool],
    threshold: float,
    *,
    block: int = _DEFAULT_BLOCK,
    distances: Callable[..., Any] | None = None,
) -> list[tuple[int, int, float]]:
    """``(i, j, distance)`` for pairs from DIFFERENT videos closer than
    ``threshold``, skipping pairs where neither side is a target (they can't
    change what gets demoted). The metric runs on blocks of at most
    ``2 * block`` rows, never the whole project at once — its output is
    exactly the matching sub-matrix of the full one."""
    distances = distances or _ccip_distances
    by_video: dict[str, list[int]] = {}
    for i, v in enumerate(video_of):
        by_video.setdefault(v, []).append(i)
    vids = sorted(by_video)
    edges: list[tuple[int, int, float]] = []
    for ai, va in enumerate(vids):
        for vb in vids[ai + 1:]:
            ia, ib = by_video[va], by_video[vb]
            if not any(is_target[i] for i in ia) and not any(is_target[j] for j in ib):
                continue
            for sa in range(0, len(ia), block):
                ca = ia[sa:sa + block]
                for sb in range(0, len(ib), block):
                    cb = ib[sb:sb + block]
                    d = distances([features[i] for i in ca] + [features[j] for j in cb])
                    sub = np.asarray(d)[:len(ca), len(ca):]
                    for x, y in zip(*np.nonzero(sub < threshold), strict=True):
                        i, j = ca[int(x)], cb[int(y)]
                        if is_target[i] or is_target[j]:
                            edges.append((i, j, float(sub[x, y])))
    return edges


def assign_duplicates(
    n: int,
    edges: list[tuple[int, int, float]],
    is_target: list[bool],
    scores: list[float],
    prefer: list[bool] | None = None,
) -> dict[int, list[tuple[int, float]]]:
    """``{keeper: [(dropped, distance), ...]}`` without chaining.

    Protected frames are visited first (they always stay and act as
    keepers), then targets — ``prefer``-ed ones first (frames the user
    hand-cropped: removing one would delete its crop), then by best score.
    A target with an edge to an
    existing keeper is dropped against the nearest one; otherwise it becomes
    a keeper itself. So every dropped frame is directly within the threshold
    of the frame that stays — ``a~b, b~c`` never removes ``a`` and ``c``
    because of ``b``.
    """
    adj: dict[int, dict[int, float]] = {}
    for i, j, d in edges:
        adj.setdefault(i, {})[j] = d
        adj.setdefault(j, {})[i] = d
    pref = prefer or [False] * n
    order = sorted(range(n), key=lambda i: (is_target[i], not pref[i], -scores[i], i))
    keepers: set[int] = set()
    out: dict[int, list[tuple[int, float]]] = {}
    for i in order:
        near = [(d, k) for k, d in adj.get(i, {}).items() if k in keepers]
        if not is_target[i] or not near:
            keepers.add(i)
            continue
        d, k = min(near)
        out.setdefault(k, []).append((i, d))
    return out


def dedup_across_videos(
    *,
    project: Project,
    cfg: DedupConfig,
    targets: Targets = None,
    dry_run: bool = False,
    progress: PipelineProgress | None = None,
    stage: str | None = None,
    extract: Callable[..., Any] | None = None,
    distances: Callable[..., Any] | None = None,
) -> CrossDedupReport:
    """Find (and unless ``dry_run``, demote) duplicates across videos.

    ``targets`` says which frames may be demoted (see :data:`Targets`).
    ``stage`` names an already running progress stage to post messages to;
    the caller owns its start/done.
    """
    progress = progress or NULL_PROGRESS

    def msg(text: str) -> None:
        if stage:
            progress.stage_message(stage, text)

    stems = _source_stems(project)
    records = _last_records(project)
    pngs: list[Path] = []
    video_of: list[str] = []
    char_of: list[str] = []
    if project.kept_dir.exists():
        for p in sorted(project.kept_dir.iterdir()):
            if not p.is_file() or p.suffix != ".png" or p.stem.endswith("_crop"):
                continue
            stem = _stem_for(p.name, stems)
            if stem is None:
                continue
            rec = records.get(p.stem)
            pngs.append(p)
            video_of.append(stem)
            char_of.append(rec.character_slug if rec is not None else "default")

    def targeted(i: int) -> bool:
        if targets is None:
            return True
        if video_of[i] not in targets:
            return False
        chars = targets[video_of[i]]
        return chars is None or char_of[i] in chars

    is_target = [targeted(i) for i in range(len(pngs))]
    empty = CrossDedupReport(
        inspected=len(pngs), groups=(), removed=0, removed_by_stem={},
        threshold=cfg.distance_threshold,
    )
    if len(set(video_of)) < 2 or not any(is_target):
        return empty

    msg(f"across videos: embedding {len(pngs)} crops")
    feats = _embed_with_cache(
        project, pngs, batch_size=cfg.embed_batch_size, extract=extract,
        on_progress=lambda done, total: msg(f"across videos: embedding {done}/{total} new crops"),
    )
    msg("across videos: comparing")

    def score(i: int) -> float:
        rec = records.get(pngs[i].stem)
        return rec.score if rec is not None else 0.0


    groups: list[CrossVideoGroup] = []
    for ch in sorted(set(char_of)):
        idx = [i for i, c in enumerate(char_of) if c == ch]
        if len({video_of[i] for i in idx}) < 2 or not any(is_target[i] for i in idx):
            continue
        local_edges = cross_video_edges(
            feats[idx], [video_of[i] for i in idx], [is_target[i] for i in idx],
            cfg.distance_threshold, distances=distances,
        )
        assigned = assign_duplicates(
            len(idx), local_edges, [is_target[i] for i in idx], [score(i) for i in idx],
            prefer=[has_crop(pngs[i]) for i in idx],
        )
        for k, drops in assigned.items():
            groups.append(CrossVideoGroup(
                character_slug=ch, keeper=pngs[idx[k]].name,
                drops=tuple(CrossVideoDrop(pngs[idx[j]].name, d) for j, d in drops),
            ))
    # Riskiest first: the loosest match, then the biggest group.
    groups.sort(key=lambda g: (-g.max_distance, -len(g.drops), g.keeper))

    removed_by_stem: dict[str, int] = {}
    if not dry_run and groups:
        removed_by_stem = demote_frames(
            project, [d.name for g in groups for d in g.drops], cfg=cfg,
        )
    report = CrossDedupReport(
        inspected=len(pngs), groups=tuple(groups),
        removed=sum(removed_by_stem.values()), removed_by_stem=removed_by_stem,
        threshold=cfg.distance_threshold,
    )
    n = report.drop_count
    msg(f"across videos: {n} duplicate{'s' if n != 1 else ''} in {len(groups)} group"
        f"{'s' if len(groups) != 1 else ''}" + (" (preview)" if dry_run else ""))
    return report


def demote_frames(project: Project, names: list[str], *, cfg: DedupConfig) -> dict[str, int]:
    """Move kept frames (png filenames) to rejected/ — or delete them, per
    ``cfg.move_to_rejected`` — and log them as not kept. Names that are no
    longer in ``kept/`` are skipped. Returns ``{video_stem: count}``."""
    stems = _source_stems(project)
    by_stem: dict[str, list[Path]] = {}
    for name in names:
        p = project.kept_dir / name
        stem = _stem_for(name, stems)
        if stem is None or not p.is_file():
            continue
        by_stem.setdefault(stem, []).append(p)
    out: dict[str, int] = {}
    for stem, paths in by_stem.items():
        for p in paths:
            _move_or_delete(p, project, move_to_rejected=cfg.move_to_rejected)
        _append_dedup_metadata(project, stem, paths, set(range(len(paths))))
        out[stem] = len(paths)
    return out


# ---------------------------------------------------------------------------
# Manual "all videos" scan: preview first, apply on confirm
# ---------------------------------------------------------------------------

DEDUP_ALL_STAGES: list[tuple[str, str]] = [("dedup_all", "Duplicates across videos")]
PREVIEW_NAME = "cross_dedup_preview.json"


def preview_path(project: Project) -> Path:
    return project.root / "output" / PREVIEW_NAME


def _stamp(p: Path) -> list[int] | None:
    try:
        return list(_file_key(p))
    except OSError:
        return None


def run_dedup_all_scan(
    *, project: Project, cfg: DedupConfig,
    progress: PipelineProgress | None = None,
    release_models: bool = True,
    extract: Callable[..., Any] | None = None,
    distances: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Dry-run the cross-video pass over EVERY video and save the result as
    the preview the UI shows. Moves nothing — :func:`apply_preview` does,
    after the user confirms."""
    import json
    from datetime import UTC, datetime

    progress = progress or NULL_PROGRESS
    progress.stage_start("dedup_all", "Duplicates across videos")
    try:
        report = dedup_across_videos(
            project=project, cfg=cfg, targets=None, dry_run=True,
            progress=progress, stage="dedup_all", extract=extract, distances=distances,
        )
    except Exception as exc:
        progress.stage_fail("dedup_all", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if release_models and extract is None:
            from neme_anima.pipeline import _release_pipeline_models

            _release_pipeline_models()
    kd = project.kept_dir
    preview = {
        "version": 2,
        "created_at": datetime.now(UTC).isoformat(),
        "threshold": report.threshold,
        "inspected": report.inspected,
        "drop_count": report.drop_count,
        "largest_group": max((len(g.drops) + 1 for g in report.groups), default=0),
        # Riskiest first (see dedup_across_videos). ``stamp`` = [mtime_ns,
        # size] at scan time: apply skips any file that changed since.
        "groups": [
            {
                "character": g.character_slug,
                "keeper": g.keeper,
                "keeper_stamp": _stamp(kd / g.keeper),
                "max_distance": round(g.max_distance, 6),
                "drops": [
                    {"name": d.name, "distance": round(d.distance, 6),
                     "stamp": _stamp(kd / d.name)}
                    for d in g.drops
                ],
            }
            for g in report.groups
        ],
    }
    target = preview_path(project)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(preview, indent=2), encoding="utf-8")
    tmp.replace(target)
    n = report.drop_count
    progress.stage_done(
        "dedup_all",
        message=f"{n} duplicate{'s' if n != 1 else ''} in {len(report.groups)} group"
        f"{'s' if len(report.groups) != 1 else ''} — review before removing",
    )
    return preview


def load_preview(project: Project) -> dict[str, Any] | None:
    import json

    try:
        raw = json.loads(preview_path(project).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict) or raw.get("version") != 2:
        return None
    if not isinstance(raw.get("groups"), list):
        return None
    return raw


def discard_preview(project: Project) -> None:
    preview_path(project).unlink(missing_ok=True)


def _unchanged(project: Project, name: Any, stamp: Any) -> bool:
    if not isinstance(name, str) or "/" in name or "\\" in name:
        return False
    return stamp is not None and _stamp(project.kept_dir / name) == stamp


def preview_actionable(project: Project, preview: dict[str, Any]) -> tuple[list[str], int]:
    """``(drops to remove now, groups skipped)``. A group whose keeper is
    gone or changed since the scan is skipped whole — so applying a stale
    preview can never remove every copy of a shot — and so is any drop that
    changed (a re-extract reuses filenames for different frames)."""
    names: list[str] = []
    skipped = 0
    for g in preview["groups"]:
        if not isinstance(g, dict) or not _unchanged(
            project, g.get("keeper"), g.get("keeper_stamp"),
        ):
            skipped += 1
            continue
        for d in g.get("drops", []):
            if isinstance(d, dict) and _unchanged(project, d.get("name"), d.get("stamp")):
                names.append(d["name"])
    return names, skipped


def apply_preview(project: Project, *, cfg: DedupConfig) -> dict[str, int]:
    """Demote exactly the previewed duplicates that are still as scanned
    (see :func:`preview_actionable`). The preview is removed."""
    preview = load_preview(project)
    if preview is None:
        raise FileNotFoundError("no duplicate preview to apply")
    names, skipped = preview_actionable(project, preview)
    removed = demote_frames(project, names, cfg=cfg)
    discard_preview(project)
    return {"removed": sum(removed.values()), "skipped_groups": skipped}
