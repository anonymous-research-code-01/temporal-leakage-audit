"""
Evaluation Metrics -- Section 4.2 of the paper
================================================
Implements:
  - Top-1 accuracy         (EK55, EGTEA)
  - Mean Top-5 Recall      (EK100 primary metric)
  - Approximate A-MT5R     (post-hoc joint diagnostic; Supplementary S5)
"""

import numpy as np
import torch


def top1_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return float((preds == targets).float().mean().item()) * 100.0


def mean_top5_recall(logits: torch.Tensor,
                     targets: torch.Tensor,
                     num_classes: int) -> float:
    """
    Mean Top-5 Recall: for each class that appears in targets,
    compute the fraction of its instances in the top-5 predictions,
    then average across seen classes.

    This is the primary EK100 metric used in the paper.
    """
    top5 = logits.topk(5, dim=-1).indices       # (N, 5)
    hits = (top5 == targets.unsqueeze(1)).any(dim=-1).float()

    per_class_recall = {}
    for c in targets.unique().tolist():
        mask = (targets == c)
        per_class_recall[c] = hits[mask].mean().item()

    return float(np.mean(list(per_class_recall.values()))) * 100.0


def approx_action_mt5r(verb_logits: torch.Tensor,
                        noun_logits: torch.Tensor,
                        verb_targets: torch.Tensor,
                        noun_targets: torch.Tensor,
                        valid_actions: list) -> float:
    """
    Validation-conditioned A-MT5R diagnostic (Supplementary Section S5).

    Scores each (verb, noun) pair from valid_actions as
        s(v, n) = log p(v) + log p(n)
    and returns mean Top-5 Recall over candidate actions.

    NOTE: This metric is conditioned on the validation-split action set
    and is NOT directly comparable to the standard EK100 Action MT5R.
    It is reported as a post-hoc diagnostic only (not optimised by the model).

    Parameters
    ----------
    verb_logits, noun_logits : (N, num_verb), (N, num_noun)
    verb_targets, noun_targets : (N,) long
    valid_actions : list of (verb_class, noun_class) pairs
    """
    log_pv = torch.log_softmax(verb_logits, dim=-1).cpu().numpy()
    log_pn = torch.log_softmax(noun_logits, dim=-1).cpu().numpy()

    actions = np.array(valid_actions)            # (A, 2)
    v_idx = actions[:, 0]
    n_idx = actions[:, 1]

    # Score matrix: (N, A)
    scores = log_pv[:, v_idx] + log_pn[:, n_idx]

    top5_idx = np.argpartition(scores, -5, axis=1)[:, -5:]

    vt = verb_targets.cpu().numpy()
    nt = noun_targets.cpu().numpy()

    per_action_recall = {}
    for a_idx, (av, an) in enumerate(valid_actions):
        mask = (vt == av) & (nt == an)
        if not mask.any():
            continue
        hit = np.any(top5_idx[mask] == a_idx, axis=1).mean()
        per_action_recall[a_idx] = float(hit)

    if not per_action_recall:
        return 0.0
    return float(np.mean(list(per_action_recall.values()))) * 100.0
