"""
Reproduce Training Result Tables
============================================================
Reads the per-run JSON files saved by train.py and aggregates
them into the paper tables. Run AFTER all training experiments.

Usage
-----
python scripts/reproduce_training_tables.py \
    --results_dir results/training_summaries
"""

import argparse
import json
import os
import numpy as np
from scipy import stats


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def mean_std(values):
    arr = np.array(values, dtype=float)
    return arr.mean(), arr.std(ddof=1)


def ci_95(values):
    arr = np.array(values, dtype=float)
    n = len(arr)
    if n < 2:
        return (arr[0], arr[0])
    se = arr.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, df=n - 1)
    m = arr.mean()
    return (m - t * se, m + t * se)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results/training_summaries')
    args = parser.parse_args()
    d = args.results_dir

    print("\n" + "="*60)
    print("EK55 Seed-Stability Table")
    print("="*60)
    v_vals, n_vals = [], []
    for seed in [42, 123, 456]:
        path = os.path.join(d, f'ek55_ce_seed{seed}.json')
        if not os.path.exists(path):
            print(f"  Missing: {path}")
            continue
        r = load_json(path)['best_metrics']
        v, n = r['v_top1'], r['n_top1']
        v_vals.append(v); n_vals.append(n)
        print(f"  Seed {seed}: V-Top1={v:.2f}%  N-Top1={n:.2f}%")
    if v_vals:
        vm, vs = mean_std(v_vals); nm, ns = mean_std(n_vals)
        print(f"  Mean±Std: V={vm:.2f}±{vs:.2f}  N={nm:.2f}±{ns:.2f}")

    print("\n" + "="*60)
    print("EK100 CE vs Verb-only RW (3-seed)")
    print("="*60)
    for variant, label in [('ce', 'CE'), ('verb_rw', 'Verb-only RW')]:
        vmt5r, nmt5r = [], []
        for seed in [42, 123, 456]:
            path = os.path.join(d, f'ek100_{variant}_seed{seed}.json')
            if not os.path.exists(path):
                print(f"  Missing: {path}")
                continue
            r = load_json(path)['best_metrics']
            vmt5r.append(r.get('v_mt5r', 0))
            nmt5r.append(r.get('n_mt5r', 0))
        if vmt5r:
            vm, vs = mean_std(vmt5r); nm, ns = mean_std(nmt5r)
            vci = ci_95(vmt5r); nci = ci_95(nmt5r)
            vcv = 100 * vs / vm; ncv = 100 * ns / nm
            print(f"\n  {label}:")
            print(f"    V-MT5R: {vm:.2f}±{vs:.2f}  "
                  f"CI=[{vci[0]:.2f},{vci[1]:.2f}]  CV={vcv:.1f}%")
            print(f"    N-MT5R: {nm:.2f}±{ns:.2f}  "
                  f"CI=[{nci[0]:.2f},{nci[1]:.2f}]  CV={ncv:.1f}%")

    # Paired t-test
    ce_v, rw_v = [], []
    for seed in [42, 123, 456]:
        for lst, var in [(ce_v, 'ce'), (rw_v, 'verb_rw')]:
            path = os.path.join(d, f'ek100_{var}_seed{seed}.json')
            if os.path.exists(path):
                lst.append(load_json(path)['best_metrics'].get('v_mt5r', 0))
    if len(ce_v) == 3 and len(rw_v) == 3:
        _, p = stats.ttest_rel(ce_v, rw_v)
        print(f"\n  Paired t-test V-MT5R: p={p:.2f}")

    print("\n" + "="*60)
    print("Cross-Benchmark Start/Stop Performance")
    print("="*60)
    datasets = [
        ('ek55', 'EK55', ['v_top1', 'n_top1']),
        ('ek100', 'EK100', ['v_top1', 'n_top1', 'v_mt5r']),
        ('egtea', 'EGTEA', ['v_avg', 'n_avg']),
    ]
    for prefix, name, metrics in datasets:
        for anchor in ['start', 'stop']:
            path = os.path.join(d, 'protocol_ablation', f'{prefix}_{anchor}.json')
            if not os.path.exists(path):
                print(f"  Missing: {path}")
                continue
            r = load_json(path)['best_metrics']
            vals = {m: r.get(m, 'N/A') for m in metrics}
            print(f"  {name} [{anchor}]: " +
                  "  ".join(f"{m}={v:.2f}%" if isinstance(v, float)
                             else f"{m}={v}" for m, v in vals.items()))

    print("\n✅ Training tables reproduced.")


if __name__ == '__main__':
    main()
