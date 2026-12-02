// Threshold fields the Settings pages expose (per-project and global
// defaults). Pulled from src/neme_anima/config.py. Keep in sync with
// THRESHOLD_FIELDS in src/neme_anima/global_settings.py — the server refuses
// a global default for any field not listed there.

export type ThresholdField = {
  name: string;
  type: "number" | "boolean";
  placeholder: string;
  help: string;
};

export type ThresholdSection = { key: string; label: string; fields: ThresholdField[] };

export const THRESHOLD_SECTIONS: ThresholdSection[] = [
  { key: "scene", label: "Scene detection", fields: [
      { name: "threshold", type: "number", placeholder: "27.0",
        help: "PySceneDetect content threshold. Higher = fewer scene cuts (only big visual changes split). Default 27." },
      { name: "min_scene_len_frames", type: "number", placeholder: "8",
        help: "Minimum scene length in frames. Shorter scenes are merged into the previous one." },
    ]},
  { key: "detect", label: "Detection", fields: [
      { name: "person_score_min", type: "number", placeholder: "0.35",
        help: "Minimum YOLO confidence (0–1) to keep a person detection. Higher = fewer false positives but more missed people." },
      { name: "frame_stride", type: "number", placeholder: "4",
        help: "Run detection every Nth frame. 4 at 24 fps = 6 effective fps. Higher = faster but coarser." },
      { name: "detect_faces", type: "boolean", placeholder: "false",
        help: "Also run face detection. Adds ~45% to detect time and isn't used by the current matcher; leave off unless you're experimenting." },
    ]},
  { key: "track", label: "Tracking", fields: [
      { name: "track_thresh", type: "number", placeholder: "0.25",
        help: "ByteTrack detection threshold for starting new tracks. Higher = fewer, more confident tracks." },
      { name: "match_thresh", type: "number", placeholder: "0.8",
        help: "IoU threshold for associating detections with existing tracks. Higher = stricter matching, more track breaks." },
      { name: "min_tracklet_len", type: "number", placeholder: "3",
        help: "Discard tracklets shorter than this many frames. Filters out flickers and one-off detections." },
    ]},
  { key: "identify", label: "Identification", fields: [
      { name: "body_max_distance_strict", type: "number", placeholder: "0.15",
        help: "CCIP body-embedding distance below this counts as a high-confidence match to a reference. Lower = stricter." },
      { name: "body_max_distance_loose", type: "number", placeholder: "0.20",
        help: "Looser CCIP distance for medium-confidence matches. Should be ≥ strict." },
      { name: "sample_frames_per_tracklet", type: "number", placeholder: "5",
        help: "Frames sampled per tracklet to compute its averaged body embedding. More = stabler match, slower." },
    ]},
  { key: "frame_select", label: "Frame selection", fields: [
      { name: "candidate_cap", type: "number", placeholder: "20",
        help: "For long tracklets, score this many evenly-spaced frames as candidates. Caps the per-tracklet cost." },
      { name: "dedup_min_frame_gap", type: "number", placeholder: "4",
        help: "Picked frames must be at least this many frames apart, so kept frames don't all land on the same instant." },
      { name: "top_k_short", type: "number", placeholder: "1",
        help: "How many frames to keep from a short tracklet (≈ ≤1s of footage)." },
      { name: "top_k_long", type: "number", placeholder: "3",
        help: "How many frames to keep from a long tracklet (≥ 5s of footage)." },
    ]},
  { key: "crop", label: "Crop", fields: [
      { name: "longest_side", type: "number", placeholder: "1024",
        help: "Resize each saved crop so its longest edge is this many pixels. Aspect ratio is preserved." },
      { name: "pad_ratio", type: "number", placeholder: "0.10",
        help: "Extra padding around the person bbox, as a fraction of bbox size. 0.10 = 10% margin on each side." },
    ]},
  { key: "tag", label: "Tagging", fields: [
      { name: "general_threshold", type: "number", placeholder: "0.35",
        help: "WD14 confidence cutoff for general tags. Lower = more tags (noisier); higher = fewer (cleaner)." },
      { name: "character_threshold", type: "number", placeholder: "0.85",
        help: "WD14 confidence cutoff for character tags. Kept high to avoid false character matches." },
    ]},
  { key: "dedup", label: "Dedup (kept crops)", fields: [
      { name: "distance_threshold", type: "number", placeholder: "0.02",
        help: "CCIP distance below which two crops are considered duplicates. Always-on dedup runs between identify and tag — this knob just tunes how aggressive it is. Default 0.02 only collapses near-pixel-identical crops; well below the 0.15 same-character threshold so different poses survive." },
      { name: "lookback_frames", type: "number", placeholder: "1000",
        help: "Maximum frame_idx delta between two crops for them to be duplicate-eligible. Restricts dedup to a sliding temporal window so visually similar but temporally distant shots stay distinct. Default 1000 ≈ 40 seconds at 24 fps. 0 = compare across the whole video (legacy)." },
      { name: "move_to_rejected", type: "boolean", placeholder: "true",
        help: "When on, duplicates move to rejected/ so you can recover them. Off = duplicates are deleted outright." },
      { name: "cross_video", type: "boolean", placeholder: "false",
        help: "Also compare a video's kept crops with every OTHER video's (no time window), so a shot repeated across episodes — OP/ED, recaps, reused animation — is kept once. Only the video just processed loses frames; other videos' frames always win. Off by default: without a window, distinct but very similar shots can collapse too. Sources → \"Duplicates across videos\" runs it over all videos with a preview." },
    ]},
];
