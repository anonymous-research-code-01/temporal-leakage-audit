"""
Training Losses -- Section 3.7 of the paper
=============================================
Three loss variants evaluated in the paper:

  CE          : cross-entropy with label smoothing (epsilon=0.05)
  full_rw     : inverse-sqrt frequency reweighting on BOTH verb and noun
  verb_only_rw: reweighting on verb head only; noun head uses plain CE

Reweighting formula (Section 3.7):
    w_c = 1 / sqrt(N_c + 1)
    clipped to [0.3, 3.0] and normalised to mean 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def label_smoothed_ce(logits: torch.Tensor,
                       targets: torch.Tensor,
                       epsilon: float = 0.05,
                       weight: torch.Tensor = None) -> torch.Tensor:
    """
    Cross-entropy with label smoothing, optionally class-weighted.

    Parameters
    ----------
    logits  : (batch, num_classes)
    targets : (batch,) long
    epsilon : smoothing coefficient (default 0.05)
    weight  : (num_classes,) float tensor or None
    """
    n = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)

    # Smoothed target distribution
    smooth_loss = -log_probs.mean(dim=-1)                   # (batch,)
    nll_loss    = -log_probs.gather(dim=-1,
                                    index=targets.unsqueeze(1)).squeeze(1)

    if weight is not None:
        w = weight[targets]
        smooth_loss = smooth_loss * w
        nll_loss    = nll_loss    * w

    loss = (1 - epsilon) * nll_loss + epsilon * smooth_loss
    return loss.mean()


def make_reweight(class_counts: np.ndarray,
                  clip_min: float = 0.3,
                  clip_max: float = 3.0) -> torch.Tensor:
    """
    Build the inverse-sqrt frequency weight vector.

    Parameters
    ----------
    class_counts : array of per-class training sample counts
    clip_min / clip_max : weight clipping bounds (default 0.3 / 3.0)

    Returns
    -------
    Tensor of shape (num_classes,), normalised to mean 1.
    """
    w = 1.0 / np.sqrt(class_counts.astype(np.float32) + 1.0)
    w = np.clip(w, clip_min, clip_max)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class AnticipateLoss(nn.Module):
    """
    Combined verb + noun loss with optional frequency reweighting.

    Parameters
    ----------
    verb_counts : per-class training counts for verb (or None for CE)
    noun_counts : per-class training counts for noun (or None for CE)
    variant     : 'ce' | 'full_rw' | 'verb_only_rw'
    lam         : noun loss coefficient lambda (default 0.5)
    epsilon     : label smoothing epsilon (default 0.05)
    """

    def __init__(self,
                 verb_counts=None,
                 noun_counts=None,
                 variant: str = 'ce',
                 lam: float = 0.5,
                 epsilon: float = 0.05):
        super().__init__()
        assert variant in ('ce', 'full_rw', 'verb_only_rw')
        self.variant = variant
        self.lam = lam
        self.epsilon = epsilon

        verb_w = None
        noun_w = None

        if variant in ('full_rw', 'verb_only_rw') and verb_counts is not None:
            verb_w = make_reweight(verb_counts)

        if variant == 'full_rw' and noun_counts is not None:
            noun_w = make_reweight(noun_counts)

        self.register_buffer('verb_w', verb_w)
        self.register_buffer('noun_w', noun_w)

    def forward(self,
                verb_logits: torch.Tensor,
                noun_logits: torch.Tensor,
                verb_targets: torch.Tensor,
                noun_targets: torch.Tensor) -> torch.Tensor:
        verb_loss = label_smoothed_ce(
            verb_logits, verb_targets, self.epsilon,
            weight=self.verb_w
        )
        noun_loss = label_smoothed_ce(
            noun_logits, noun_targets, self.epsilon,
            weight=self.noun_w
        )
        return verb_loss + self.lam * noun_loss
