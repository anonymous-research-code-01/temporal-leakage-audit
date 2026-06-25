"""
Reproduce Audit Result Tables
=============================

With dataset paths, this script runs the timestamp-level and support-aware
audits. Without dataset paths, it prints the pre-computed CSV summaries in
results/audit_reports/, allowing reviewers to verify the reported numbers
without downloading the full datasets or feature LMDBs.
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _print_csv(path, title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    if not os.path.exists(path):
        print(f"Missing pre-computed file: {path}")
        return False
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        print("No rows found.")
        return False
    print(" | ".join(reader.fieldnames))
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in reader.fieldnames))
    return True


def _print_precomputed(output_dir):
    ok1 = _print_csv(
        os.path.join(output_dir, "timestamp_audit.csv"),
        "Timestamp-Level Leakage Audit (pre-computed)",
    )
    ok2 = _print_csv(
        os.path.join(output_dir, "support_aware_audit.csv"),
        "Support-Aware Boundary-Contact Audit (pre-computed)",
    )
    if ok1 and ok2:
        print("\n✅ Pre-computed audit tables loaded.")
    else:
        print("\nSome pre-computed audit files are missing.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ek55_lmdb')
    parser.add_argument('--ek55_ann')
    parser.add_argument('--ek100_lmdb')
    parser.add_argument('--ek100_ann')
    parser.add_argument('--egtea_lmdb', help='Path template with {split} placeholder')
    parser.add_argument('--egtea_ann', help='Ann template with {split} placeholder')
    parser.add_argument('--output_dir', default='results/audit_reports')
    args = parser.parse_args()

    required = [args.ek55_lmdb, args.ek55_ann, args.ek100_lmdb,
                args.ek100_ann, args.egtea_lmdb, args.egtea_ann]
    if not all(required):
        print("Dataset/LMDB paths were not provided; printing pre-computed audit summaries.")
        _print_precomputed(args.output_dir)
        return

    # Defer these imports so the pre-computed path does not require lmdb.
    from audit.timestamp_audit import run_audit
    from audit.support_aware_audit import run_support_audit

    os.makedirs(args.output_dir, exist_ok=True)
    all_timestamp = []
    all_support = {}

    print("\n" + "="*60)
    print("Timestamp-level audit")
    print("="*60)

    datasets = [
        ('EK55',  args.ek55_lmdb,  args.ek55_ann,  60),
        ('EK100', args.ek100_lmdb, args.ek100_ann, 50),
    ]
    for split in [1, 2, 3]:
        datasets.append((
            f'EGTEA_S{split}',
            args.egtea_lmdb.format(split=split),
            args.egtea_ann.format(split=split),
            24,
        ))

    for name, lmdb_path, ann_path, fps in datasets:
        for anchor in ('start', 'stop'):
            print(f"\n{name} [{anchor}]")
            r = run_audit(lmdb_path, ann_path, fps,
                          anchor=anchor, indexing='causal_floor')
            r['dataset'] = name
            all_timestamp.append(r)
            fname = f"{name.lower()}_{anchor}.json"
            with open(os.path.join(args.output_dir, fname), 'w') as fh:
                json.dump(r, fh, indent=2)

    csv_path = os.path.join(args.output_dir, 'timestamp_audit.csv')
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=all_timestamp[0].keys())
        writer.writeheader(); writer.writerows(all_timestamp)
    print(f"\nSaved timestamp audit CSV to {csv_path}")

    print("\n" + "="*60)
    print("Support-aware audit")
    print("="*60)

    support_datasets = [('EK100', args.ek100_lmdb, args.ek100_ann, 50)]
    for split in [1, 2, 3]:
        support_datasets.append((
            f'EGTEA_S{split}',
            args.egtea_lmdb.format(split=split),
            args.egtea_ann.format(split=split),
            24,
        ))

    for name, lmdb_path, ann_path, fps in support_datasets:
        print(f"\n{name}")
        r = run_support_audit(lmdb_path, ann_path, fps,
                              rho_values=(0.0, 0.125, 0.25, 0.5))
        all_support[name] = r
        fname = f"support_aware_{name.lower()}.json"
        with open(os.path.join(args.output_dir, fname), 'w') as fh:
            json.dump({str(k): v for k, v in r.items()}, fh, indent=2)

    rows = []
    for name, res in all_support.items():
        row = {'dataset': name}
        for rho, vals in res.items():
            row[f'rho_{rho}s_sample_pct'] = vals['sample_contact_pct']
        rows.append(row)

    support_csv = os.path.join(args.output_dir, 'support_aware_audit.csv')
    with open(support_csv, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved support-aware audit CSV to {support_csv}")
    print("\n✅ All audit tables reproduced.")


if __name__ == '__main__':
    main()
