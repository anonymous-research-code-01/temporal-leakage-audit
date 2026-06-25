"""
EK100 Dataset
=============
Dataset class used for ALL EK100 results reported in the paper,
including the 3-seed CE vs. Verb-only RW comparison
and the Start/Stop protocol ablation.

EK100-specific construction note
---------------------------------
Unlike EK55 and EGTEA (which treat every annotation row as an
independent sample), EK100 uses a per-video sliding window over the
annotation sequence:

    window_size = 5   (rows of context preceding the target row)
    horizon     = 3   (rows following the target row that are skipped)

Only rows at indices [window_size, len(video_df) - horizon) are used as
prediction targets. This is the construction that produces the
63,344 / 8,589 train / val counts reported in Supplementary Section S1
of the paper.

Each sample uses start-anchored causal-floor sampling (Algorithm 1).
"""

import lmdb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from datasets.sampling import (
    make_offsets, build_sample_keys, read_features,
    FEATURE_DIM, MIN_VALID_FEATURES,
)

# EK100 feature frame rate (public RULSTM release)
FPS_EK100 = 50

# Annotation CSV column names (RULSTM format)
CSV_COLS = ["uid", "video_id", "start_frame", "stop_frame",
            "verb_class", "noun_class", "action_class"]


class EK100Dataset(Dataset):
    """
    EK100 dataset with per-video sliding-window construction.

    Parameters
    ----------
    lmdb_path   : path to the RGB feature LMDB
    ann_path    : path to training.csv or validation.csv
    protocol    : 'start' (causal) or 'stop' (leaky)
    window_size : sliding-window history length (default: 5)
    horizon     : number of future rows to skip (default: 3)
    """

    def __init__(self,
                 lmdb_path: str,
                 ann_path: str,
                 protocol: str = 'start',
                 window_size: int = 5,
                 horizon: int = 3):
        assert protocol in ('start', 'stop')
        self.lmdb_path = lmdb_path
        self.protocol = protocol

        offsets = make_offsets(FPS_EK100)

        # Index LMDB
        env = lmdb.open(lmdb_path, readonly=True, lock=False,
                        readahead=False, meminit=False)
        video_frames = {}
        all_keys = set()
        with env.begin() as txn:
            for k, _ in txn.cursor():
                key = k.decode()
                all_keys.add(key)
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

        # Load annotations
        df = pd.read_csv(ann_path, header=None, names=CSV_COLS)
        df['video_id'] = df['video_id'].astype(str).str.strip()

        # Build samples using per-video sliding window
        self.samples = []
        discarded = 0
        for vid in df['video_id'].unique():
            vid_df = df[df['video_id'] == vid].reset_index(drop=True)
            vf = video_frames.get(vid, [])
            if not vf:
                continue
            for i in range(window_size, len(vid_df) - horizon):
                row = vid_df.iloc[i]
                anchor = int(row['start_frame'] if protocol == 'start'
                             else row['stop_frame'])
                keys = build_sample_keys(vid, anchor, vf, offsets, all_keys)
                if keys is None:
                    discarded += 1
                    continue
                self.samples.append({
                    'keys': keys,
                    'verb': int(row['verb_class']),
                    'noun': int(row['noun_class']),
                })

        print(f"EK100 [{protocol}] {ann_path.split('/')[-1]}: "
              f"{len(self.samples):,} samples  ({discarded} discarded)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        env = lmdb.open(self.lmdb_path, readonly=True,
                        lock=False, readahead=False, meminit=False)
        X = read_features(env, s['keys'])
        env.close()
        return (torch.from_numpy(X),
                torch.tensor(s['verb'], dtype=torch.long),
                torch.tensor(s['noun'], dtype=torch.long))
