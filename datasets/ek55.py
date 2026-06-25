"""
EK55 Dataset
============
Used for the EK55 seed-stability and protocol
ablation study.

Unlike EK100, every annotation row in the validation CSV is treated as
an independent sample (no sliding window). This produces 4,663 validation
samples with zero discarded (Supplementary Section S1).

Feature frame rate: 60 fps (public RULSTM release).
"""

import lmdb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from datasets.sampling import (
    make_offsets, build_sample_keys, read_features, FEATURE_DIM,
)

FPS_EK55 = 60
CSV_COLS = ["uid", "video_id", "start_frame", "stop_frame",
            "verb_class", "noun_class", "action_class"]


class EK55Dataset(Dataset):
    """
    EK55 dataset.

    Parameters
    ----------
    lmdb_path : path to the RGB feature LMDB
    ann_path  : path to training.csv or validation.csv (RULSTM format)
    protocol  : 'start' (causal) or 'stop' (leaky)
    """

    def __init__(self, lmdb_path: str, ann_path: str, protocol: str = 'start'):
        assert protocol in ('start', 'stop')
        self.lmdb_path = lmdb_path
        self.protocol = protocol

        offsets = make_offsets(FPS_EK55)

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

        # Build samples — every row is independent (no sliding window)
        self.samples = []
        discarded = 0
        for _, row in df.iterrows():
            vid = row['video_id']
            vf  = video_frames.get(vid, [])
            if not vf:
                continue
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

        print(f"EK55 [{protocol}] {ann_path.split('/')[-1]}: "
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
