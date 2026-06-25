"""
Training Script
===============
Trains the GRU baseline on EK55, EK100, or EGTEA Gaze+.
Driven by a YAML config file; see configs/ for examples.

Usage
-----
# EK55, seed 42
python train.py --config configs/ek55/ce_seed42.yaml

# EK100 CE, seed 42
python train.py --config configs/ek100/ce_seed42.yaml

# EK100 Verb-only RW, seed 42
python train.py --config configs/ek100/verb_rw_seed42.yaml

# EK55 Start/Stop protocol ablation
python train.py --config configs/protocol_ablation/ek55_start.yaml
python train.py --config configs/protocol_ablation/ek55_stop.yaml
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from datasets.ek55 import EK55Dataset
from datasets.ek100 import EK100Dataset
from datasets.egtea import EGTEADataset
from losses import AnticipateLoss
from metrics import top1_accuracy, mean_top5_recall
from models.gru_baseline import GRUBaseline


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(cfg: dict, split: str):
    """Load the correct dataset class according to cfg['dataset']."""
    ds = cfg['dataset'].lower()
    protocol = cfg.get('protocol', 'start')
    lmdb_path = cfg['lmdb_path']

    if ds == 'ek55':
        ann = cfg[f'ann_{split}']
        return EK55Dataset(lmdb_path, ann, protocol=protocol)

    elif ds == 'ek100':
        ann = cfg[f'ann_{split}']
        return EK100Dataset(lmdb_path, ann, protocol=protocol,
                            window_size=cfg.get('window_size', 5),
                            horizon=cfg.get('horizon', 3))

    elif ds.startswith('egtea'):
        split_id = cfg.get('split_id', 1)
        ann = cfg[f'ann_{split}'].format(split=split_id)
        lmdb = lmdb_path.format(split=split_id)
        return EGTEADataset(lmdb, ann, protocol=protocol)

    else:
        raise ValueError(f"Unknown dataset: {ds}")


def compute_class_counts(dataset, num_verbs: int, num_nouns: int):
    """
    Count per-class training samples for frequency reweighting.
    Iterates over the precomputed sample list (no LMDB reads needed).
    """
    verb_counts = np.zeros(num_verbs, dtype=np.float32)
    noun_counts = np.zeros(num_nouns, dtype=np.float32)
    for s in dataset.samples:
        verb_counts[s['verb']] += 1
        noun_counts[s['noun']] += 1
    # Replace zeros with 1 to avoid division by zero for unseen classes
    verb_counts = np.maximum(verb_counts, 1)
    noun_counts = np.maximum(noun_counts, 1)
    return verb_counts, noun_counts


def train(cfg: dict):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['seed'])

    # Datasets & loaders
    train_ds = load_dataset(cfg, 'train')
    val_ds   = load_dataset(cfg, 'val')

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                               shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'],
                               shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = GRUBaseline(
        feat_dim=cfg.get('feat_dim', 1024),
        hidden=cfg.get('hidden', 256),
        num_verbs=cfg['num_verbs'],
        num_nouns=cfg['num_nouns'],
    ).to(device)

    # Class counts for reweighting (computed only when needed)
    loss_variant = cfg.get('loss_variant', 'ce')
    verb_counts, noun_counts = None, None
    if loss_variant in ('full_rw', 'verb_only_rw'):
        verb_counts, noun_counts = compute_class_counts(
            train_ds, cfg['num_verbs'], cfg['num_nouns']
        )
        print(f"  Reweighting: computed counts for "
              f"{cfg['num_verbs']} verbs / {cfg['num_nouns']} nouns")

    # Loss
    loss_fn = AnticipateLoss(
        verb_counts=verb_counts,
        noun_counts=noun_counts,
        variant=loss_variant,
        lam=cfg.get('lambda', 0.5),
        epsilon=cfg.get('label_smoothing', 0.05),
    ).to(device)

    # Optimiser & scheduler
    optimizer = AdamW(model.parameters(),
                      lr=cfg.get('lr', 1e-3),
                      weight_decay=cfg.get('weight_decay', 1e-2))
    scheduler = CosineAnnealingLR(optimizer,
                                   T_max=cfg.get('epochs', 30),
                                   eta_min=cfg.get('lr_min', 1e-5))

    best_score = -1
    patience_left = cfg.get('patience', 7)
    best_metrics = {}
    save_path = cfg.get('checkpoint_path', 'checkpoint_best.pt')

    for epoch in range(1, cfg.get('epochs', 30) + 1):
        # Train
        model.train()
        for X, v, n in train_loader:
            X, v, n = X.to(device), v.to(device), n.to(device)
            vl, nl = model(X)
            loss = loss_fn(vl, nl, v, n)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validate
        model.eval()
        all_vl, all_nl, all_vt, all_nt = [], [], [], []
        with torch.no_grad():
            for X, v, n in val_loader:
                X = X.to(device)
                vl, nl = model(X)
                all_vl.append(vl.cpu())
                all_nl.append(nl.cpu())
                all_vt.append(v)
                all_nt.append(n)

        vl_cat = torch.cat(all_vl)
        nl_cat = torch.cat(all_nl)
        vt_cat = torch.cat(all_vt)
        nt_cat = torch.cat(all_nt)

        v_top1 = top1_accuracy(vl_cat, vt_cat)
        n_top1 = top1_accuracy(nl_cat, nt_cat)
        score  = v_top1 + n_top1

        ds = cfg['dataset'].lower()
        if ds == 'ek100':
            v_mt5r = mean_top5_recall(vl_cat, vt_cat, cfg['num_verbs'])
            n_mt5r = mean_top5_recall(nl_cat, nt_cat, cfg['num_nouns'])
            print(f"Ep {epoch:02d} | V-MT5R={v_mt5r:.2f}%  N-MT5R={n_mt5r:.2f}%  "
                  f"V-T1={v_top1:.2f}%")
            score = v_mt5r + n_mt5r
            cur_metrics = {'v_mt5r': v_mt5r, 'n_mt5r': n_mt5r, 'v_top1': v_top1}
        else:
            print(f"Ep {epoch:02d} | V-Top1={v_top1:.2f}%  N-Top1={n_top1:.2f}%")
            cur_metrics = {'v_top1': v_top1, 'n_top1': n_top1}

        if score > best_score:
            best_score = score
            best_metrics = cur_metrics
            patience_left = cfg.get('patience', 7)
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ saved best  (score={best_score:.2f})")
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"  Early stopping at epoch {epoch}")
                break

    print("\n=== Best validation metrics ===")
    for k, v in best_metrics.items():
        print(f"  {k}: {v:.4f}%")

    result_path = cfg.get('result_path', None)
    if result_path:
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        with open(result_path, 'w') as fh:
            json.dump({'seed': cfg['seed'],
                       'protocol': cfg.get('protocol', 'start'),
                       'loss_variant': cfg.get('loss_variant', 'ce'),
                       'best_metrics': best_metrics}, fh, indent=2)
        print(f"  Result saved to {result_path}")

    return best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True,
                        help='Path to YAML config file')
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    train(cfg)


if __name__ == '__main__':
    main()
