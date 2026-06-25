"""
Support-Aware Leakage Audit -- Section 3.5 of the paper
=========================================================
Extends the timestamp-level audit by modeling a feature extractor's
temporal receptive field as a symmetric support window of radius rho.

A sampled feature at frame f (timestamp f/fps) is flagged as having
boundary contact with the target action [t_s, t_e] if:
    [f/fps - rho, f/fps + rho] ∩ [t_s/fps, t_e/fps] != ∅

rho=0 recovers the timestamp-level audit exactly.

Reproduces the support-aware audit results of the paper:
    rho=0.000s -> EK100 0.0%, EGTEA S1/S2/S3 0.0%
    rho=0.125s -> EK100 0.1%, EGTEA S1/S2/S3 0.0%
    rho=0.250s -> all 100.0%   (equals delta_min = 0.25s)
    rho=0.500s -> all 100.0%

Usage
-----
python audit/support_aware_audit.py \
    --lmdb  PATH_TO_LMDB \
    --ann   PATH_TO_VALIDATION_CSV \
    --fps   50 \
    --name  EK100 \
    --rho   0 0.125 0.25 0.5 \
    --output results/audit_reports/support_aware_ek100.json
"""

import argparse, bisect, json, os
import numpy as np
import pandas as pd
import lmdb

TIME_STEPS = np.array([2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25])


def build_video_frames(lmdb_path: str) -> dict:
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
    idx = bisect.bisect_right(frame_list, q) - 1
    return frame_list[idx] if idx >= 0 else None


def run_support_audit(lmdb_path: str,
                      ann_path: str,
                      fps: float,
                      rho_values: tuple = (0.0, 0.125, 0.25, 0.5)) -> dict:
    """
    Run support-aware audit under start-anchored causal-floor sampling,
    for each value of rho (feature-support radius in seconds).

    Parameters
    ----------
    lmdb_path  : path to the RGB feature LMDB
    ann_path   : path to the RULSTM-format validation CSV
    fps        : feature frame rate
    rho_values : iterable of support radii (seconds)

    Returns
    -------
    dict mapping rho -> {sample_contact_pct, feature_contact_pct, n_samples}
    """
    offsets = np.floor(TIME_STEPS * fps).astype(int)
    video_frames = build_video_frames(lmdb_path)

    df = pd.read_csv(ann_path, header=None,
                     names=["uid", "video_id", "start_frame", "stop_frame",
                            "verb_class", "noun_class", "action_class"])
    df["video_id"] = df["video_id"].astype(str).str.strip()

    # Convert annotation frames to seconds once
    results = {}
    for rho in rho_values:
        rho_frames = rho * fps
        n_samples = 0
        n_features = 0
        contact_features = 0
        contact_samples = 0

        for _, row in df.iterrows():
            start = int(row["start_frame"])
            stop  = int(row["stop_frame"])
            vid   = row["video_id"]
            vf    = video_frames.get(vid, [])
            if not vf:
                continue

            n_samples += 1
            targets = np.maximum(start - offsets, 1)
            sample_contact = False

            for q in targets:
                f = causal_floor(vf, q)
                if f is None:
                    continue
                n_features += 1
                # Support window [f - rho_frames, f + rho_frames]
                # overlaps [start, stop] iff f + rho_frames >= start
                #                         and f - rho_frames <= stop
                if (f + rho_frames >= start) and (f - rho_frames <= stop):
                    contact_features += 1
                    sample_contact = True

            if sample_contact:
                contact_samples += 1

        results[rho] = {
            "rho_sec":             rho,
            "n_samples":           n_samples,
            "sample_contact_pct":  round(100 * contact_samples / max(n_samples, 1), 1),
            "feature_contact_pct": round(100 * contact_features / max(n_features, 1), 1),
        }
        print(f"  rho={rho:.3f}s  sample-contact={results[rho]['sample_contact_pct']:.1f}%  "
              f"feature-contact={results[rho]['feature_contact_pct']:.1f}%")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Support-aware leakage audit (Section 3.5)"
    )
    parser.add_argument("--lmdb",   required=True)
    parser.add_argument("--ann",    required=True)
    parser.add_argument("--fps",    type=float, required=True)
    parser.add_argument("--name",   default="dataset")
    parser.add_argument("--rho",    type=float, nargs="+",
                        default=[0.0, 0.125, 0.25, 0.5],
                        help="Support radii in seconds (default: 0 0.125 0.25 0.5)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    print(f"\nSupport-aware audit: {args.name}  (fps={args.fps})")
    results = run_support_audit(args.lmdb, args.ann, args.fps,
                                rho_values=args.rho)

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump({"dataset": args.name, "results":
                       {str(k): v for k, v in results.items()}}, fh, indent=2)
        print(f"  Saved to {args.output}")

    return results


if __name__ == "__main__":
    main()
