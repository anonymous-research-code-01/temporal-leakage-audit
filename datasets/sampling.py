"""
Causal Feature Sampling -- Algorithm 1 / Equation 1 in the paper
=================================================================
Implements:
    j(q) = max{j : phi_j <= q}      (causal-floor indexing)
    q_{i,k} = t^i_s - delta_k       (start-anchored sampling)

Fixed temporal offsets matching the public RULSTM feature pipeline:
    delta_k in {2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25} seconds

Samples with fewer than MIN_VALID_FEATURES causal-floor features are
discarded. Remaining missing positions are zero-padded.
"""

import bisect
import numpy as np

# Fixed anticipation offsets (seconds), matching RULSTM public release
TIME_STEPS = np.array([2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25])
K = len(TIME_STEPS)            # number of input frames
FEATURE_DIM = 1024             # TSN RGB feature dimension
MIN_VALID_FEATURES = 4         # discard samples with fewer valid features


def make_offsets(fps: float) -> np.ndarray:
    """Convert TIME_STEPS to frame offsets for a given fps."""
    return np.floor(TIME_STEPS * fps).astype(int)


def causal_floor_idx(sorted_frames: list, q: int) -> int:
    """
    Return the largest frame number <= q from sorted_frames.
    Returns None if no such frame exists.

    Implements j(q) = max{j : phi_j <= q}  (Equation 1).
    """
    idx = bisect.bisect_right(sorted_frames, q) - 1
    return sorted_frames[idx] if idx >= 0 else None


def build_sample_keys(video_id: str,
                      anchor_frame: int,
                      sorted_frames: list,
                      offsets: np.ndarray,
                      all_keys: set) -> list:
    """
    Build the list of LMDB keys for one annotation instance.

    Parameters
    ----------
    video_id      : video identifier string
    anchor_frame  : anchor frame (start_frame for causal, stop_frame for leaky)
    sorted_frames : sorted list of available frame numbers for this video
    offsets       : frame-unit offsets (from make_offsets)
    all_keys      : set of all valid LMDB keys

    Returns
    -------
    List of K elements; each is either an LMDB key string or None (missing).
    Returns None if the sample has fewer than MIN_VALID_FEATURES valid features.
    """
    targets = np.maximum(anchor_frame - offsets, 1)
    keys = []
    for q in targets:
        f = causal_floor_idx(sorted_frames, int(q))
        if f is not None:
            key = f"{video_id}_frame_{f:010d}.jpg"
            keys.append(key if key in all_keys else None)
        else:
            keys.append(None)

    valid_count = sum(k is not None for k in keys)
    return keys if valid_count >= MIN_VALID_FEATURES else None


def read_features(env, keys: list, feature_dim: int = FEATURE_DIM) -> np.ndarray:
    """
    Read features from LMDB for a pre-built key list.
    Missing positions (None keys) are zero-padded.

    Returns array of shape (K, feature_dim), dtype float32.
    """
    X = np.zeros((len(keys), feature_dim), dtype=np.float32)
    with env.begin() as txn:
        for i, key in enumerate(keys):
            if key is None:
                continue
            val = txn.get(key.encode())
            if val is not None:
                X[i] = np.frombuffer(val, dtype=np.float32)
    return X
