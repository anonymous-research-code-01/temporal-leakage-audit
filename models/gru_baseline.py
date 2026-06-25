"""
GRU Baseline Model -- Section 3.6 of the paper
================================================
Single-layer GRU with LayerNorm, MLP, and two independent prediction
heads (verb, noun). Contains no attention, language guidance, or
multi-modal fusion.

Architecture (Section 3.6):
    Input: K=8 TSN RGB features, each d=1024 dimensional
    GRU:   hidden_size=256, single layer
    MLP:   256 -> 512 -> 256, ReLU, dropout 0.4 / 0.3
    Heads: two linear layers (verb, noun)

Parameters: ~1.4 M (anticipation model only; frozen TSN excluded).
"""

import torch
import torch.nn as nn


class GRUBaseline(nn.Module):
    """
    Parameters
    ----------
    feat_dim   : input feature dimension (default 1024, TSN RGB)
    hidden     : GRU hidden size (default 256)
    num_verbs  : number of verb classes
    num_nouns  : number of noun classes
    dropout1   : dropout after first MLP layer (default 0.4)
    dropout2   : dropout after second MLP layer (default 0.3)
    """

    def __init__(self,
                 feat_dim: int = 1024,
                 hidden: int = 256,
                 num_verbs: int = 97,
                 num_nouns: int = 300,
                 dropout1: float = 0.4,
                 dropout2: float = 0.3):
        super().__init__()

        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(512, hidden),
            nn.ReLU(),
            nn.Dropout(dropout2),
        )
        self.verb_head = nn.Linear(hidden, num_verbs)
        self.noun_head = nn.Linear(hidden, num_nouns)

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : (batch, K, feat_dim)

        Returns
        -------
        verb_logits : (batch, num_verbs)
        noun_logits : (batch, num_nouns)
        """
        _, h = self.gru(x)          # h: (1, batch, hidden)
        h = h.squeeze(0)            # (batch, hidden)
        h = self.norm(h)
        z = self.mlp(h)
        return self.verb_head(z), self.noun_head(z)
