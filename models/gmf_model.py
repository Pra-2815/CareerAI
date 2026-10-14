"""
models/gmf_model.py
===================
Generalized Matrix Factorization (GMF) for career recommendation.

Key design decision
-------------------
New students at inference time are NOT in the training embedding table.
Instead, the student embedding is a **learned linear projection** of the
student's binary/weighted skill vector (dimension = #KG entities).
This makes the model fully inductive: any unseen skill vector maps to an
embedding without retraining.

Architecture
------------
  student_proj  : Linear(n_ents → emb_dim)           ← skill-vector encoder
  career_emb    : Embedding(n_occs, emb_dim)          ← learned career latent

  score(s, c)   = σ( dot_product(student_proj(skill_vec), career_emb[c]) )
              using element-wise product summed (GMF-style) + linear output

Training
--------
  BCE loss with negative sampling (random negatives per positive interaction).

Usage
-----
  from models.gmf_model import GMFModel, build_skill_matrix
  skill_mat = build_skill_matrix(students_df, kg)   # (N, n_ents) float32 tensor
  model = GMFModel(n_ents, n_occs, emb_dim=32)
  # training loop …
  scores = model.score_student(skill_vec)            # (n_occs,)
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))

from kg import KnowledgeGraph, get_kg  # noqa: E402


# ── skill-vector builder ──────────────────────────────────────────────────────

def build_skill_matrix(
    students_df,
    kg: Optional[KnowledgeGraph] = None,
) -> tuple[torch.Tensor, list[str]]:
    """
    Build a (N_students, n_entities) float32 tensor from the students DataFrame.

    Each row is a binary indicator vector: 1.0 if the student has that KG entity key,
    0.0 otherwise.

    Returns (skill_matrix, ordered_student_ids)
    """
    if kg is None:
        kg = get_kg()
    n_ents = len(kg.entities)
    ent_index = kg.ent_index  # {entity_key: int}

    rows = []
    student_ids = list(students_df["student_id"])
    for _, row in students_df.iterrows():
        vec = np.zeros(n_ents, dtype=np.float32)
        if isinstance(row["skills"], str) and row["skills"]:
            for key in row["skills"].split(";"):
                key = key.strip()
                i = ent_index.get(key)
                if i is not None:
                    vec[i] = 1.0
        rows.append(vec)

    skill_mat = torch.from_numpy(np.stack(rows, axis=0))  # (N, n_ents)
    return skill_mat, student_ids


# ── model ─────────────────────────────────────────────────────────────────────

class GMFModel(nn.Module):
    """
    Generalized Matrix Factorization with an inductive student encoder.

    Parameters
    ----------
    n_ents   : number of KG entity nodes (= skill vector dimension)
    n_occs   : number of occupation / career nodes
    emb_dim  : embedding dimension for both student and career
    dropout  : dropout between layers
    """

    def __init__(
        self,
        n_ents: int,
        n_occs: int,
        emb_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_ents = n_ents
        self.n_occs = n_occs
        self.emb_dim = emb_dim

        # Inductive student encoder: skill vector → latent
        self.student_proj = nn.Sequential(
            nn.Linear(n_ents, emb_dim * 2, bias=True),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, emb_dim, bias=True),
        )

        # Career latent embeddings
        self.career_emb = nn.Embedding(n_occs, emb_dim)
        nn.init.xavier_uniform_(self.career_emb.weight)

        # GMF output layer: element-wise product → scalar
        self.output_layer = nn.Linear(emb_dim, 1, bias=True)

    def encode_student(self, skill_vec: torch.Tensor) -> torch.Tensor:
        """
        skill_vec : (..., n_ents) float tensor
        Returns   : (..., emb_dim) student latent
        """
        return self.student_proj(skill_vec)

    def forward(
        self,
        skill_vecs: torch.Tensor,     # (B, n_ents)
        career_ids: torch.Tensor,     # (B,) LongTensor
    ) -> torch.Tensor:
        """
        Returns sigmoid scores in [0, 1], shape (B,).
        """
        s_emb = self.encode_student(skill_vecs)          # (B, emb_dim)
        c_emb = self.career_emb(career_ids)              # (B, emb_dim)
        gmf = s_emb * c_emb                              # element-wise
        logits = self.output_layer(gmf).squeeze(-1)      # (B,)
        return torch.sigmoid(logits)

    # ── inference helpers ──────────────────────────────────────────────────────

    def score_student(self, skill_vec: torch.Tensor) -> torch.Tensor:
        """
        Score all careers for a single student.

        skill_vec : (n_ents,) float tensor
        Returns   : (n_occs,) float tensor of scores in [0, 1]
        """
        self.eval()
        with torch.no_grad():
            sv = skill_vec.unsqueeze(0).expand(self.n_occs, -1)  # (n_occs, n_ents)
            cids = torch.arange(self.n_occs, dtype=torch.long)
            return self.forward(sv, cids)                         # (n_occs,)

    def score_batch_students(self, skill_mat: torch.Tensor) -> torch.Tensor:
        """
        Score all careers for a batch of students.

        skill_mat : (N, n_ents)
        Returns   : (N, n_occs)
        """
        self.eval()
        N = skill_mat.shape[0]
        with torch.no_grad():
            s_emb = self.encode_student(skill_mat)          # (N, emb_dim)
            c_emb = self.career_emb.weight                  # (n_occs, emb_dim)
            # Broadcast: (N, 1, emb_dim) * (1, n_occs, emb_dim) → (N, n_occs, emb_dim)
            gmf = s_emb.unsqueeze(1) * c_emb.unsqueeze(0)  # (N, n_occs, emb_dim)
            logits = self.output_layer(gmf).squeeze(-1)     # (N, n_occs)
            return torch.sigmoid(logits)
