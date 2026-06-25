# Temporal Leakage Audit for Egocentric Action Anticipation

**Anonymous WACV 2027 Submission**

> This repository accompanies the paper *"Auditing Temporal Leakage in Egocentric Action Anticipation Benchmarks"* submitted to WACV 2027. All author and institutional information has been removed for blind review.

---

## What this code reproduces

| Paper result | Script / Config |
|---|---|
| Timestamp leakage audit (0.0% vs 99.1–100%) | `scripts/reproduce_audit_tables.py` |
| EK55 protocol ablation (Start vs Stop vs NN) | `configs/protocol_ablation/` |
| Support-aware audit (ρ sweep) | `scripts/reproduce_audit_tables.py` |
| EK55 seed-stability table | `configs/ek55/` × 3 seeds |
| EK100 multi-seed CE vs Verb-only RW | `configs/ek100/` × 6 runs |
| EK100 per-seed V-MT5R breakdown | aggregated by `scripts/reproduce_training_tables.py` |
| Cross-benchmark Start/Stop performance | `configs/protocol_ablation/` |

---

## Repository structure

```
temporal-leakage-audit/
├── README.md
├── requirements.txt
│
├── audit/
│   ├── timestamp_audit.py        # Timestamp-level leakage (Tables 1 & 2)
│   └── support_aware_audit.py    # Support-aware leakage (support-aware audit table)
│
├── datasets/
│   ├── sampling.py               # Algorithm 1: causal-floor, zero-padding
│   ├── ek55.py                   # Row-independent sampling
│   ├── ek100.py                  # Sliding window (history=5, horizon=3)
│   └── egtea.py
│
├── models/
│   └── gru_baseline.py           # GRU + LayerNorm + MLP + 2 heads (~1.4M params)
│
├── losses.py                     # CE + label smoothing + Full/Verb-only RW
├── metrics.py                    # Top-1, MT5R, A-MT5R diagnostic
├── train.py                      # Config-driven training
│
├── configs/
│   ├── ek55/                     # ce_seed{42,123,456}.yaml
│   ├── ek100/                    # ce/verb_rw × seed{42,123,456}
│   ├── egtea/                    # ce_s{1,2,3}_seed42.yaml
│   └── protocol_ablation/        # ek55/ek100 × start/stop
│
├── scripts/
│   ├── reproduce_audit_tables.py
│   └── reproduce_training_tables.py
│
└── results/
    ├── audit_reports/            # Pre-computed audit CSVs
    └── training_summaries/       # Pre-computed per-run JSON results
```

---

## Required external data

This code requires the publicly available RULSTM pre-extracted features:

- **EK55 RGB LMDB** — [RULSTM public release](https://github.com/fpv-iplab/rulstm)
- **EK100 RGB LMDB** — [RULSTM EK100 release](https://github.com/fpv-iplab/rulstm)
- **EGTEA RGB features** — [RULSTM EGTEA release](https://github.com/fpv-iplab/rulstm)
- **Annotation CSVs** — RULSTM-format `training.csv` / `validation.csv` per dataset

No dataset files are included. Update the `PATH/TO/...` placeholders in the YAML configs before running.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Timestamp leakage audit

```bash
# EK55 start (causal): expect 0.0% leaked
python audit/timestamp_audit.py \
    --lmdb PATH/TO/EK55/RGB_LMDB \
    --ann  PATH/TO/ek55_rulstm/validation.csv \
    --fps  60 --name EK55 --anchor start \
    --output results/audit_reports/ek55_start.json

# EK55 stop (leaky): expect 99.1% leaked
python audit/timestamp_audit.py \
    --lmdb PATH/TO/EK55/RGB_LMDB \
    --ann  PATH/TO/ek55_rulstm/validation.csv \
    --fps  60 --name EK55 --anchor stop \
    --output results/audit_reports/ek55_stop.json

# All datasets at once:
python scripts/reproduce_audit_tables.py \
    --ek55_lmdb  PATH/TO/EK55/RGB_LMDB \
    --ek55_ann   PATH/TO/ek55_rulstm/validation.csv \
    --ek100_lmdb PATH/TO/EK100/RGB_LMDB \
    --ek100_ann  PATH/TO/ek100_rulstm/validation.csv \
    --egtea_lmdb "PATH/TO/egtea/TSN-C_3_egtea_action_CE_s{split}_rgb_model_best_fcfull_hd" \
    --egtea_ann  "PATH/TO/egtea/validation{split}.csv" \
    --output_dir results/audit_reports
```

---

## Support-aware audit

```bash
python audit/support_aware_audit.py \
    --lmdb PATH/TO/EK100/RGB_LMDB \
    --ann  PATH/TO/ek100_rulstm/validation.csv \
    --fps  50 --name EK100 \
    --rho  0 0.125 0.25 0.5 \
    --output results/audit_reports/support_aware_ek100.json
```

---

## Training experiments

```bash
# EK55 seed stability
python train.py --config configs/ek55/ce_seed42.yaml
python train.py --config configs/ek55/ce_seed123.yaml
python train.py --config configs/ek55/ce_seed456.yaml

# EK100 CE vs Verb-only RW (3 seeds each)
python train.py --config configs/ek100/ce_seed42.yaml
python train.py --config configs/ek100/verb_rw_seed42.yaml
# ... seeds 123 and 456

# Start/Stop protocol comparisons
python train.py --config configs/protocol_ablation/ek55_start.yaml
python train.py --config configs/protocol_ablation/ek55_stop.yaml
python train.py --config configs/protocol_ablation/ek100_start.yaml
python train.py --config configs/protocol_ablation/ek100_stop.yaml

# Aggregate into paper tables
python scripts/reproduce_training_tables.py
```

---

## Pre-computed results

The `results/` directory contains pre-computed outputs matching the
numbers reported in the paper. These allow verification of the key
findings without re-running all training experiments.

---

## Random seeds

Multi-seed experiments use seeds `42`, `123`, `456`.
Single-seed experiments (Start/Stop ablation) use seed `42`.
Seeds are fixed via `torch.manual_seed`, `numpy.random.seed`, `random.seed`.

---

## EK100 dataset construction note

EK100 uses a per-video sliding window over the annotation sequence:

```python
window_size = 5   # preceding annotation rows used as context
horizon     = 3   # following annotation rows skipped after target
```

This produces 63,344 / 8,589 train / val samples (Supplementary S1).
See `datasets/ek100.py` for details.

**Note:** `window_size` and `horizon` refer to annotation-sequence
positions, not the anticipation time τ_a = 1 s.

---

## Anonymity

This repository has been prepared for anonymous peer review:
- No author names, email addresses, or institutional affiliations
- Data paths use `PATH/TO/...` placeholders
- No pre-trained weights included
- No external tracking or logging services
