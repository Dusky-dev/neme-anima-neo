"""Cross-video dedup: compares kept crops of different videos.

CCIP is replaced by fakes: each frame's "feature" is a vector looked up by
filename, and the distance is Euclidean, so a test states which frames are
duplicates by giving them the same vector.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neme_anima.config import DedupConfig
from neme_anima.dedup import (
    FEATURE_CACHE_NAME,
    apply_preview,
    cross_video_edges,
    dedup_across_videos,
    dedup_kept_for_video,
    load_preview,
    run_dedup_all_scan,
)
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project

CFG = DedupConfig(distance_threshold=0.05)


@pytest.fixture
def project(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    for name in ("ep01", "ep02", "ep03"):
        v = tmp_path / f"{name}.mkv"
        v.write_bytes(b"")
        p.add_source(v)
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    return p


VECTORS: dict[str, np.ndarray] = {}


def frame(project: Project, stem: str, idx: int, vec, *, score=0.5, char="default",
          kept=True) -> str:
    """Write a kept frame + sidecar + metadata row; return its png name."""
    name = f"{stem}__s0_t{idx}_f{idx * 10}"
    Image.new("RGB", (4, 4)).save(project.kept_dir / f"{name}.png")
    (project.kept_dir / f"{name}.txt").write_text("1girl")
    MetadataLog(project.metadata_path).append(FrameRecord(
        filename=name, kept=kept, scene_idx=0, tracklet_id=idx, frame_idx=idx * 10,
        timestamp_seconds=0.0, bbox=(0, 0, 4, 4), ccip_distance=0.1, sharpness=1.0,
        visibility=1.0, aspect=1.0, score=score, video_stem=stem, character_slug=char,
    ))
    VECTORS[f"{name}.png"] = np.asarray(vec, dtype=np.float32)
    return f"{name}.png"


calls: list[list[str]] = []


def fake_extract(paths):
    calls.append([p.name for p in paths])
    return np.stack([VECTORS[p.name] for p in paths])


def fake_distances(feats):
    f = np.stack(feats)
    return np.linalg.norm(f[:, None, :] - f[None, :, :], axis=-1)


@pytest.fixture(autouse=True)
def _reset():
    VECTORS.clear()
    calls.clear()


def run(project, **kw):
    return dedup_across_videos(
        project=project, cfg=kw.pop("cfg", CFG), extract=fake_extract,
        distances=fake_distances, **kw,
    )


def kept(project):
    return sorted(p.name for p in project.kept_dir.glob("*.png"))


def last_row(project, png):
    rows = [r for r in MetadataLog(project.metadata_path).iter_records()
            if r.filename == png[:-4]]
    return rows[-1]


def test_same_shot_in_two_episodes_is_kept_once(project):
    a = frame(project, "ep01", 1, [0, 0], score=0.4)
    b = frame(project, "ep02", 1, [0, 0], score=0.9)
    c = frame(project, "ep02", 2, [5, 5])
    report = run(project)
    assert report.removed == 1 and report.removed_by_stem == {"ep01": 1}
    assert kept(project) == sorted([b, c])
    assert (project.rejected_dir / a).exists()
    assert (project.rejected_dir / a.replace(".png", ".txt")).exists()
    assert last_row(project, a).kept is False


def test_frames_of_other_videos_are_protected(project):
    a = frame(project, "ep01", 1, [0, 0], score=0.1)  # protected, lower score
    b = frame(project, "ep02", 1, [0, 0], score=0.9)
    report = run(project, targets={"ep02": None})
    assert kept(project) == [a]
    assert report.groups[0].keeper == a
    assert [d.name for d in report.groups[0].drops] == [b]
    assert report.groups[0].drops[0].distance == 0.0


def test_two_protected_frames_never_lose_anything(project):
    a = frame(project, "ep01", 1, [0, 0])
    b = frame(project, "ep02", 1, [0, 0])
    report = run(project, targets={"ep03": None})
    assert report.groups == () and kept(project) == sorted([a, b])


def test_different_characters_are_not_compared(project):
    a = frame(project, "ep01", 1, [0, 0], char="default")
    b = frame(project, "ep02", 1, [0, 0], char="kazuma")
    assert run(project).groups == ()
    assert kept(project) == sorted([a, b])


def test_same_video_pairs_are_left_to_the_windowed_pass(project):
    a = frame(project, "ep01", 1, [0, 0])
    b = frame(project, "ep01", 2, [0, 0])
    assert run(project).groups == ()
    assert kept(project) == sorted([a, b])


def test_crop_derivatives_and_rejected_rows_are_ignored(project):
    a = frame(project, "ep01", 1, [0, 0])
    Image.new("RGB", (4, 4)).save(project.kept_dir / a.replace(".png", "_crop.png"))
    frame(project, "ep02", 1, [0, 0])
    report = run(project)
    assert report.inspected == 2
    assert len(report.groups) == 1


def test_three_copies_keep_the_best(project):
    a = frame(project, "ep01", 1, [0.00, 0], score=0.2)
    b = frame(project, "ep02", 1, [0.01, 0], score=0.8)
    c = frame(project, "ep03", 1, [0.02, 0], score=0.5)
    report = run(project)
    assert kept(project) == [b]
    assert report.removed_by_stem == {"ep01": 1, "ep03": 1}
    assert {a, c} == {d.name for d in report.groups[0].drops}


def test_no_chaining_through_a_middle_frame(project):
    """a~b and b~c but a is far from c, and b scores lowest: dropping b must
    not drag a and c into one group — both survive."""
    a = frame(project, "ep01", 1, [0.00, 0], score=0.9)
    b = frame(project, "ep02", 1, [0.04, 0], score=0.1)
    c = frame(project, "ep03", 1, [0.08, 0], score=0.8)
    report = run(project)
    assert kept(project) == sorted([a, c])
    assert [(g.keeper, [d.name for d in g.drops]) for g in report.groups] == [(a, [b])]


def test_only_active_characters_of_the_target_video_can_lose_frames(project):
    """An automatic run regenerates only the video's active characters;
    another character's curated frames in the same video are protected."""
    a = frame(project, "ep01", 1, [0, 0], score=0.9, char="kazuma")
    b = frame(project, "ep02", 1, [0, 0], score=0.1, char="kazuma")  # curated, inactive
    c = frame(project, "ep01", 2, [3, 3], score=0.9)
    d = frame(project, "ep02", 2, [3, 3], score=0.1)  # active ("default")
    report = run(project, targets={"ep02": {"default"}})
    assert kept(project) == sorted([a, b, c])
    assert [dr.name for g in report.groups for dr in g.drops] == [d]


def test_riskiest_groups_come_first(project):
    frame(project, "ep01", 1, [0.00, 0], score=0.9)
    frame(project, "ep02", 1, [0.00, 0])
    frame(project, "ep01", 2, [5.00, 0], score=0.9)
    loose = frame(project, "ep02", 2, [5.04, 0])
    report = run(project, dry_run=True)
    assert [d.name for d in report.groups[0].drops] == [loose]
    assert report.groups[0].max_distance == pytest.approx(0.04, abs=1e-4)


def test_dry_run_moves_nothing(project):
    a = frame(project, "ep01", 1, [0, 0])
    b = frame(project, "ep02", 1, [0, 0])
    report = run(project, dry_run=True)
    assert report.drop_count == 1 and report.removed == 0
    assert kept(project) == sorted([a, b])


def test_features_are_cached_by_file(project):
    frame(project, "ep01", 1, [0, 0])
    b = frame(project, "ep02", 1, [9, 9])
    run(project)
    assert sorted(n for c in calls for n in c) == sorted(VECTORS)
    calls.clear()
    run(project)
    assert calls == []  # nothing re-embedded
    # Touching a file's content re-embeds just that one.
    Image.new("RGB", (5, 5)).save(project.kept_dir / b)
    run(project)
    assert calls == [[b]]
    assert (project.root / "output" / "cache" / FEATURE_CACHE_NAME).is_file()


def test_blocks_give_the_same_edges_as_one_big_block():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(23, 3)).astype(np.float32)
    feats[15] = feats[2]
    feats[20] = feats[7]
    video_of = ["a"] * 8 + ["b"] * 8 + ["c"] * 7
    target = [True] * 23
    big = cross_video_edges(feats, video_of, target, 0.5,
                            block=1000, distances=fake_distances)
    small = cross_video_edges(feats, video_of, target, 0.5,
                              block=3, distances=fake_distances)
    assert sorted(big) == sorted(small)
    pairs = {(i, j) for i, j, _d in big}
    assert (2, 15) in pairs and (7, 20) in pairs
    # Pairs with no target side are skipped.
    only_c = [v == "c" for v in video_of]
    assert all(only_c[i] or only_c[j] for i, j, _d in cross_video_edges(
        feats, video_of, only_c, 0.5, block=3, distances=fake_distances))


def test_scan_then_apply(project):
    a = frame(project, "ep01", 1, [0, 0], score=0.1)
    b = frame(project, "ep02", 1, [0, 0], score=0.9)
    c = frame(project, "ep03", 1, [7, 7])
    preview = run_dedup_all_scan(
        project=project, cfg=CFG, extract=fake_extract, distances=fake_distances,
    )
    assert preview["drop_count"] == 1 and preview["largest_group"] == 2
    [g] = load_preview(project)["groups"]
    assert (g["character"], g["keeper"]) == ("default", b)
    assert [d["name"] for d in g["drops"]] == [a] and g["drops"][0]["distance"] == 0.0
    assert kept(project) == sorted([a, b, c])  # the scan moves nothing
    assert apply_preview(project, cfg=CFG) == {"removed": 1, "skipped_groups": 0}
    assert kept(project) == sorted([b, c])
    assert load_preview(project) is None


def test_apply_skips_a_group_whose_keeper_is_gone(project):
    a = frame(project, "ep01", 1, [0, 0], score=0.1)
    b = frame(project, "ep02", 1, [0, 0], score=0.9)
    run_dedup_all_scan(project=project, cfg=CFG, extract=fake_extract,
                       distances=fake_distances)
    (project.kept_dir / b).unlink()  # user deleted the keeper since the scan
    assert apply_preview(project, cfg=CFG) == {"removed": 0, "skipped_groups": 1}
    assert kept(project) == [a]


def test_apply_skips_frames_changed_since_the_scan(project):
    """A re-extract reuses filenames for different frames: never remove a
    file that isn't the one that was scanned."""
    a = frame(project, "ep01", 1, [0, 0], score=0.1)
    b = frame(project, "ep02", 1, [0, 0], score=0.9)
    c = frame(project, "ep01", 2, [4, 4], score=0.1)
    frame(project, "ep02", 2, [4, 4], score=0.9)
    run_dedup_all_scan(project=project, cfg=CFG, extract=fake_extract,
                       distances=fake_distances)
    Image.new("RGB", (7, 7)).save(project.kept_dir / a)  # a different frame now
    assert apply_preview(project, cfg=CFG) == {"removed": 1, "skipped_groups": 0}
    assert (project.kept_dir / a).exists() and not (project.kept_dir / c).exists()
    assert (project.kept_dir / b).exists()


def test_per_video_dedup_runs_the_cross_pass_when_enabled(project, monkeypatch):
    """dedup_kept_for_video with cross_video on — CCIP patched at the source."""
    m = pytest.importorskip("imgutils.metrics")  # GPU dependency group

    a = frame(project, "ep01", 1, [0, 0], score=0.9)
    b = frame(project, "ep02", 1, [0, 0], score=0.1)
    vec_by_size = {}
    for name in (a, b):  # tell the images apart by size
        img = Image.new("RGB", (4 + len(vec_by_size), 4))
        img.save(project.kept_dir / name)
        vec_by_size[img.size] = VECTORS[name]
    monkeypatch.setattr(m, "ccip_batch_extract_features",
                        lambda imgs: np.stack([vec_by_size[i.size] for i in imgs]))
    monkeypatch.setattr(m, "ccip_batch_differences", fake_distances)

    off = dedup_kept_for_video(project=project, video_stem="ep02", cfg=CFG)
    assert off.removed == 0 and kept(project) == sorted([a, b])
    on = DedupConfig(distance_threshold=0.05, cross_video=True)
    report = dedup_kept_for_video(project=project, video_stem="ep02", cfg=on)
    assert report.removed == 1 and kept(project) == [a]
    # ep01's frame is never demoted by ep02's run, even when it scores lower.
    frame(project, "ep02", 3, [0, 0], score=0.99)
    img = Image.new("RGB", (9, 4))
    img.save(project.kept_dir / "ep02__s0_t3_f30.png")
    vec_by_size[img.size] = np.zeros(2, dtype=np.float32)
    dedup_kept_for_video(project=project, video_stem="ep02", cfg=on)
    assert kept(project) == [a]


def test_config_and_global_defaults_know_the_field():
    from neme_anima import global_settings as gs

    assert DedupConfig().cross_video is False
    assert "cross_video" in gs.THRESHOLD_FIELDS["dedup"]
    clean = gs.sanitize({"thresholds": {"dedup": {"cross_video": True}}})
    assert clean["thresholds"]["dedup"] == {"cross_video": True}
    assert json.dumps(clean)


def test_hand_cropped_frame_is_kept_over_a_better_scoring_copy(project):
    a = frame(project, "ep01", 1, [0, 0], score=0.2)
    b = frame(project, "ep02", 1, [0, 0], score=0.9)
    Image.new("RGB", (2, 2)).save(project.kept_dir / a.replace(".png", "_crop.png"))
    run(project)
    assert (project.kept_dir / a).exists() and not (project.kept_dir / b).exists()
    assert (project.kept_dir / a.replace(".png", "_crop.png")).exists()
