"""
models/gcn_gmf.py - Unified two-layer GCN + GMF hybrid model over the CareerAI graph.

- GCN branch: two-layer dense normalised adjacency propagation (works on CPU with
  zero torch_geometric dependency).
- GMF branch: student embedding = mean of skill embeddings; elementwise product
  with career embedding -> linear -> sigmoid.
- Final score: alpha * gcn_score + (1 - alpha) * gmf_score (default alpha=0.6).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DEFAULT_ALPHA = 0.6


def build_dense_adj(kg) -> tuple[torch.Tensor, list[str], dict[str, int]]:
    """Build symmetrically normalised adjacency A_hat over (occupations + entities)."""
    occs = kg.occupations
    ents = kg.entities
    n_occs = len(occs)
    n_ents = len(ents)
    n_nodes = n_occs + n_ents
    node_names = list(occs) + list(ents)
    node_index = {name: i for i, name in enumerate(node_names)}

    A = np.eye(n_nodes, dtype=np.float32)
    for i, occ in enumerate(occs):
        for ent_key, w in kg.career_profile(occ).items():
            j = node_index.get(ent_key)
            if j is not None:
                val = float(max(w, 0.1))
                A[i, j] = val
                A[j, i] = val

    deg = A.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    A_hat = (d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]
    return torch.tensor(A_hat, dtype=torch.float32), node_names, node_index


class HybridGCNGMF(nn.Module):
    """Unified two-layer dense GCN + GMF career recommendation model."""

    def __init__(self, n_nodes: int, n_occs: int, n_ents: int, A_hat: torch.Tensor,
                 emb_dim: int = 32, hidden_dim: int = 64, dropout: float = 0.2,
                 alpha: float = DEFAULT_ALPHA):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_occs = n_occs
        self.n_ents = n_ents
        self.alpha = float(alpha)
        self.register_buffer("A_hat", A_hat)

        # GCN branch
        self.node_feat = nn.Embedding(n_nodes, hidden_dim)
        nn.init.xavier_uniform_(self.node_feat.weight)
        self.gcn_w1 = nn.Linear(hidden_dim, hidden_dim)
        self.gcn_w2 = nn.Linear(hidden_dim, emb_dim)
        self.drop = nn.Dropout(dropout)

        # GMF branch
        self.gmf_skill_emb = nn.Embedding(n_ents + 1, emb_dim, padding_idx=n_ents)
        self.gmf_occ_emb = nn.Embedding(n_occs, emb_dim)
        nn.init.normal_(self.gmf_skill_emb.weight[:-1], std=0.1)
        nn.init.normal_(self.gmf_occ_emb.weight, std=0.1)
        self.gmf_head = nn.Linear(emb_dim, 1)

    def gcn_embeddings(self) -> torch.Tensor:
        h = self.A_hat @ self.node_feat.weight
        h = F.relu(self.gcn_w1(h))
        h = self.drop(h)
        h = self.A_hat @ h
        return self.gcn_w2(h)

    def forward_scores(self, skill_idx_batch: torch.Tensor, skill_mask: torch.Tensor) -> torch.Tensor:
        """
        skill_idx_batch: (B, L) long tensor of entity indices (0..n_ents-1), padded with n_ents
        skill_mask     : (B, L) float tensor (1.0 valid, 0.0 pad)
        Returns (B, n_occs) probability scores in [0, 1].
        """
        Z = self.gcn_embeddings()
        occ_z = F.normalize(Z[:self.n_occs], dim=1)       # (n_occs, D)
        ent_z = Z[self.n_occs:]                            # (n_ents, D)
        pad_z = torch.zeros(1, ent_z.shape[1], device=ent_z.device)
        ent_z_pad = torch.cat([ent_z, pad_z], dim=0)

        # Student GCN embedding = mean of skill node embeddings
        s_gcn = (ent_z_pad[skill_idx_batch] * skill_mask.unsqueeze(-1)).sum(dim=1)
        s_gcn = s_gcn / skill_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        s_gcn = F.normalize(s_gcn, dim=1)
        gcn_logits = (s_gcn @ occ_z.T) * 4.0               # scaled cosine -> sigmoid
        gcn_prob = torch.sigmoid(gcn_logits)

        # GMF branch: mean skill embedding * career embedding -> linear -> sigmoid
        s_gmf = (self.gmf_skill_emb(skill_idx_batch) * skill_mask.unsqueeze(-1)).sum(dim=1)
        s_gmf = s_gmf / skill_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        prod = s_gmf.unsqueeze(1) * self.gmf_occ_emb.weight.unsqueeze(0)  # (B, n_occs, D)
        gmf_prob = torch.sigmoid(self.gmf_head(prod).squeeze(-1))         # (B, n_occs)

        return self.alpha * gcn_prob + (1.0 - self.alpha) * gmf_prob
