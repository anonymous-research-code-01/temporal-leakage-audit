"""
Temporal Leakage Audit -- Timestamp Level
==========================================
Implements the model-independent audit from Section 3.4 of the paper.

For each validation instance, the audit constructs the same sampled
feature set that would be used at training/evaluation time, then checks
each selected feature timestamp against [t_s, t_e].

Reproduces the timestamp-level leakage audit results (Tables 1 & 2) of the paper:
  - EK55  Start+causal: 0.0% in-action, 0.0% leaked
  - EK55  Stop+causal:  48.1% in-action, 99.1% leaked
  - EK100 Start+causal: 0.0% in-action, 0.0% leaked
  - EK100 Stop+causal:  59.6% in-action, 100.0% leaked
  - EGTEA Start+causal: 0.0% in-action, 0.0% leaked
  - EGTEA Stop+causal:  82.8% in-action, 100.0% leaked

Note on EK100 sliding-window construction
------------------------------------------
The EK100 training pipeline (datasets/ek100.py) additionally applies a
per-video sliding window (window_size=5, horizon=3) when building training
samples from the annotation sequence. This sliding-window filter affects
the sample *count* (producing 63,344 / 8,589 train / val samples reported
in Supplementary Section S1), but does NOT change whether any given
annotation row is leaky: causal-floor leakage is a property of the
annotation timestamps and available feature frames, independent of whether
the row is selected by the sliding window.

The audit here therefore correctly operates on all annotation rows.
The leakage rates (0.0% / 100.0%) reported in the timestamp audit table are valid for
both the full annotation set and the sliding-window-filtered subset.

Usage
-----
python audit/timestamp_audit.py \
    --lmdb PATH_TO_RGB_LMDB \
    --ann  PATH_TO_VALIDATION_CSV \
    --fps  60 \
    --name EK55 \
    --anchor start \
    --output results/audit_reports/ek55_start.json

python audit/timestamp_audit.py \
    --lmdb PATH_TO_RGB_LMDB \
    --ann  PATH_TO_VALIDATION_CSV \
    --fps  60 \
    --name EK55 \
    --anchor stop \
    --output results/audit_reports/ek55_stop.json
"""

import argparse, bisect, json, os
import numpy as np
import pandas as pd
import lmdb


# Fixed temporal offsets (seconds), matching the public RULSTM feature pipeline
TIME_STEPS = np.array([2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25])


def build_video_frames(lmdb_path: str) -> dict:
    """
    Index all frame numbers available in the LMDB, grouped by video id.
    Returns {video_id: sorted_list_of_frame_numbers}.
    """
    env = lmdb.open(lmdb_path, readonly=True, lock=False,
                    readahead=False, meminit=False)
    video_frames = {}
    with env.begin() as txn:
        for k, _ in txn.cursor():
            key = k.decode()
            parts = key.rsplit('_frame_', 1)
            if len(parts) == 2:
                vid = parts[0]
                try:
                    fnum = int(parts[1].replace('.jpg', ''))
                    video_frames.setdefault(vid, []).append(fnum)
                except ValueError:
                    pass
    env.close()
    for v in video_frames:
        video_frames[v] = sorted(video_frames[v])
    return video_frames


def causal_floor(frame_list: list, q: int):
    """
    Return the largest frame index <= q present in the LMDB.
    Implements j(q) = max{j : phi_j <= q}  (Equation 1 in the paper).
    Returns None if no such frame exists.
    """
    idx = bisect.bisect_right(frame_list, q) - 1
    return frame_list[idx] if idx >= 0 else None


def nearest_neighbour(frame_list: list, q: int):
    """
    Nearest-neighbour indexing (used only for the EK55 protocol ablation).
    May select a frame AFTER q, which can introduce leakage.
    """
    idx = bisect.bisect_left(frame_list, q)
    if idx == 0:
        return frame_list[0]
    if idx == len(frame_list):
        return frame_list[-1]
    if abs(frame_list[idx] - q) < abs(frame_list[idx - 1] - q):
        return frame_list[idx]
    return frame_list[idx - 1]


def run_audit(lmdb_path: str,
              ann_path: str,
              fps: float,
              anchor: str = 'start',
              indexing: str = 'causal_floor') -> dict:
    """
    Run the timestamp-level audit on one split.

    Parameters
    ----------
    lmdb_path : path to the RGB feature LMDB
    ann_path  : path to the RULSTM-format validation CSV
                columns: [uid, video_id, start_frame, stop_frame,
                          verb_class, noun_class, action_class]
    fps       : feature frame rate (EK55=60, EK100=50, EGTEA=24)
    anchor    : 'start' (causal) or 'stop' (leaky)
    indexing  : 'causal_floor' or 'nearest_neighbour'

    Returns
    -------
    dict with keys: protocol, in_action_pct, sample_leaked_pct,
                    n_samples, n_features
    """
    assert anchor in ('start', 'stop'), "anchor must be 'start' or 'stop'"
    assert indexing in ('causal_floor', 'nearest_neighbour')

    offsets = np.floor(TIME_STEPS * fps).astype(int)
    lookup = causal_floor if indexing == 'causal_floor' else nearest_neighbour

    video_frames = build_video_frames(lmdb_path)

    df = pd.read_csv(ann_path, header=None,
                     names=["uid", "video_id", "start_frame", "stop_frame",
                            "verb_class", "noun_class", "action_class"])
    df["video_id"] = df["video_id"].astype(str).str.strip()

    n_samples = 0
    n_features = 0
    in_action_count = 0
    leaked_samples = 0

    for _, row in df.iterrows():
        start = int(row["start_frame"])
        stop  = int(row["stop_frame"])
        vid   = row["video_id"]
        vf    = video_frames.get(vid, [])
        if not vf:
            continue

        n_samples += 1
        anc   = start if anchor == 'start' else stop
        targets = np.maximum(anc - offsets, 1)

        sample_leaked = False
        for q in targets:
            f = lookup(vf, q)
            if f is None:
                continue
            n_features += 1
            if start <= f <= stop:
                in_action_count += 1
                sample_leaked = True

        if sample_leaked:
            leaked_samples += 1

    in_action_pct     = round(100 * in_action_count / max(n_features, 1), 1)
    sample_leaked_pct = round(100 * leaked_samples  / max(n_samples, 1), 1)

    result = {
        "protocol":           f"{anchor}+{indexing}",
        "anchor":             anchor,
        "indexing":           indexing,
        "n_samples":          n_samples,
        "n_features":         n_features,
        "in_action_features": in_action_count,
        "in_action_pct":      in_action_pct,
        "leaked_samples":     leaked_samples,
        "sample_leaked_pct":  sample_leaked_pct,
    }

    print(f"  [{anchor}+{indexing}]  "
          f"in-action={in_action_pct}%  "
          f"sample-leaked={sample_leaked_pct}%  "
          f"(n={n_samples:,})")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Timestamp-level temporal leakage audit (Section 3.4)"
    )
    parser.add_argument("--lmdb",    required=True, help="Path to RGB feature LMDB")
    parser.add_argument("--ann",     required=True, help="Path to validation CSV")
    parser.add_argument("--fps",     type=float, required=True,
                        help="Feature frame rate (EK55=60, EK100=50, EGTEA=24)")
    parser.add_argument("--name",    default="dataset", help="Dataset name for logging")
    parser.add_argument("--anchor",  choices=["start", "stop", "both"],
                        default="both",
                        help="Anchor to audit (default: both)")
    parser.add_argument("--indexing", choices=["causal_floor", "nearest_neighbour"],
                        default="causal_floor")
    parser.add_argument("--output",  default=None,
                        help="Path to save JSON result (optional)")
    args = parser.parse_args()

    print(f"\nAuditing {args.name} (fps={args.fps})")
    print(f"  LMDB: {args.lmdb}")
    print(f"  Ann:  {args.ann}")

    results = {}
    anchors = ["start", "stop"] if args.anchor == "both" else [args.anchor]
    for anc in anchors:
        results[f"{anc}_{args.indexing}"] = run_audit(
            args.lmdb, args.ann, args.fps,
            anchor=anc, indexing=args.indexing
        )

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump({"dataset": args.name, "results": results}, fh, indent=2)
        print(f"\n  Saved to {args.output}")

    return results


if __name__ == "__main__":
    main()
