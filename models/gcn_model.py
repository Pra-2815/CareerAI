"""
models/gcn_model.py
===================
2-layer Graph Convolutional Network over the CareerAI Knowledge Graph.

Graph layout
------------
  Nodes  : all occupations  +  all skill/knowledge/tech entities (from kg.entities)
  Edges  : weighted undirected edges from kg.career_profile()
           (occ ↔ entity, weight = career_weight)

Student representation
----------------------
  Mean of the GCN embeddings of the student's skill entity nodes.

Scoring
-------
  Score(student, career_i) = cosine_similarity(student_repr, career_node_embedding_i)

Backend selection (automatic)
------------------------------
  1. Try ``torch_geometric``  →  backend = "pyg"
  2. Fall back to plain PyTorch dense A_hat matrix  →  backend = "dense-torch"

Both modes expose the **same** class interface: ``GCNModel``.

Usage
-----
  from models.gcn_model import GCNModel, build_graph_data
  graph = build_graph_data(kg)
  model = GCNModel(graph, hidden_dim=64, out_dim=32)
  # --- training loop uses model.forward() ---
  student_emb = model.student_embedding(skill_key_list)   # (out_dim,)
  scores = model.score_all_careers(student_emb)           # (n_occs,)
"""

import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))

from kg import KnowledgeGraph, get_kg  # noqa: E402

# ── backend selection ─────────────────────────────────────────────────────────
BACKEND = "dense-torch"
try:
    import torch_geometric  # noqa: F401
    from torch_geometric.nn import GCNConv  # noqa: F401
    BACKEND = "pyg"
    warnings.filterwarnings("ignore", message=".*jit.script.*")
except ImportError:
    GCNConv = None


# ── graph data container ──────────────────────────────────────────────────────

class GraphData:
    """
    Holds the KG graph in a format usable by both backends.

    Attributes
    ----------
    n_nodes     : total number of nodes (n_occs + n_ents)
    n_occs      : number of occupation nodes (indices 0 … n_occs-1)
    n_ents      : number of entity nodes     (indices n_occs … n_nodes-1)
    occ_names   : list[str] length n_occs
    ent_names   : list[str] length n_ents  (entity keys like "tech:Python")
    node_index  : {name_or_key: node_id}
    A_hat       : (n_nodes, n_nodes) torch.FloatTensor  – normalised adjacency (dense)
    edge_index  : (2, E) torch.LongTensor               – COO format (for PyG)
    edge_weight : (E,)   torch.FloatTensor               – edge weights (for PyG)
    """

    def __init__(self, kg: KnowledgeGraph):
        occs = kg.occupations
        ents = kg.entities  # list of "type:name" strings

        self.occ_names = list(occs)
        self.ent_names = list(ents)
        self.n_occs = len(occs)
        self.n_ents = len(ents)
        self.n_nodes = self.n_occs + self.n_ents

        # Node index: occupation names + entity keys
        self.node_index = {}
        for i, o in enumerate(occs):
            self.node_index[o] = i
        for j, e in enumerate(ents):
            self.node_index[e] = self.n_occs + j

        # Build weighted adjacency (symmetric, occ ↔ entity)
        N = self.n_nodes
        A = np.zeros((N, N), dtype=np.float32)
        for i, occ in enumerate(occs):
            prof = kg.career_profile(occ)
            for ent_key, w in prof.items():
                j = self.node_index.get(ent_key)
                if j is None:
                    continue
                A[i, j] = w
                A[j, i] = w  # symmetric

        # A_hat = D^{-1/2} (A + I) D^{-1/2}
        A_tilde = A + np.eye(N, dtype=np.float32)
        d = A_tilde.sum(axis=1)
        d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
        A_hat_np = d_inv_sqrt[:, None] * A_tilde * d_inv_sqrt[None, :]
        self.A_hat = torch.from_numpy(A_hat_np)  # (N, N)

        # COO edges for PyG (from the non-normalised A_tilde so GCNConv can renormalise)
        src, dst = np.nonzero(A_tilde - np.eye(N))  # skip self-loops; GCNConv adds them
        self.edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
        self.edge_weight = torch.tensor(A_tilde[src, dst], dtype=torch.float)


def build_graph_data(kg: Optional[KnowledgeGraph] = None) -> GraphData:
    if kg is None:
        kg = get_kg()
    return GraphData(kg)


# ── GCN layers ────────────────────────────────────────────────────────────────

class _DenseGCNLayer(nn.Module):
    """Single GCN layer using the pre-computed dense A_hat."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        # A_hat @ x  then linear projection
        return self.lin(A_hat @ x)


# ── main model ────────────────────────────────────────────────────────────────

class GCNModel(nn.Module):
    """
    2-layer GCN over the KG graph.

    Parameters
    ----------
    graph      : GraphData
    hidden_dim : dimension of the hidden GCN layer
    out_dim    : dimension of the final node embeddings
    dropout    : dropout rate applied between layers
    """

    def __init__(
        self,
        graph: GraphData,
        hidden_dim: int = 64,
        out_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.graph = graph
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.backend = BACKEND

        in_dim = graph.n_nodes  # one-hot / identity features

        if BACKEND == "pyg":
            self.conv1 = GCNConv(in_dim, hidden_dim, add_self_loops=True,
                                 normalize=True, improved=False)
            self.conv2 = GCNConv(hidden_dim, out_dim, add_self_loops=True,
                                 normalize=True, improved=False)
        else:
            self.conv1 = _DenseGCNLayer(in_dim, hidden_dim)
            self.conv2 = _DenseGCNLayer(hidden_dim, out_dim)

        # Register A_hat and identity as buffers (moves with .to(device))
        self.register_buffer("A_hat", graph.A_hat)
        self.register_buffer("edge_index_buf", graph.edge_index)
        self.register_buffer("edge_weight_buf", graph.edge_weight)
        # Identity feature matrix (each node = its own one-hot index)
        self.register_buffer("X_id", torch.eye(graph.n_nodes))

    def forward(self) -> torch.Tensor:
        """
        Run 2-layer GCN over all nodes.
        Returns node embedding matrix  Z  of shape (n_nodes, out_dim).
        """
        x = self.X_id  # (N, N) identity

        if self.backend == "pyg":
            h = self.conv1(x, self.edge_index_buf, self.edge_weight_buf)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            z = self.conv2(h, self.edge_index_buf, self.edge_weight_buf)
        else:
            h = F.relu(self.conv1(x, self.A_hat))
            h = F.dropout(h, p=self.dropout, training=self.training)
            z = self.conv2(h, self.A_hat)

        return z  # (N, out_dim)

    # ── inference helpers ──────────────────────────────────────────────────────

    def student_embedding(self, skill_keys: list[str]) -> torch.Tensor:
        """
        Mean GCN embedding of the student's skill entity nodes.
        Returns shape (out_dim,).  If no skills match KG nodes → zero vector.
        """
        self.eval()
        with torch.no_grad():
            Z = self.forward()  # (N, out_dim)
        idxs = []
        for k in skill_keys:
            i = self.graph.node_index.get(k)
            if i is not None:
                idxs.append(i)
        if not idxs:
            return torch.zeros(self.out_dim)
        return Z[idxs].mean(dim=0)  # (out_dim,)

    def career_embeddings(self) -> torch.Tensor:
        """
        Returns career node embeddings, shape (n_occs, out_dim).
        """
        self.eval()
        with torch.no_grad():
            Z = self.forward()
        return Z[:self.graph.n_occs]  # occupation nodes are indices 0..n_occs-1

    def score_all_careers(self, student_emb: torch.Tensor) -> torch.Tensor:
        """
        Cosine similarity between student_emb (out_dim,) and each career node.
        Returns (n_occs,) tensor of scores in [-1, 1].
        """
        career_embs = self.career_embeddings()           # (n_occs, out_dim)
        s = F.normalize(student_emb.unsqueeze(0), dim=1)   # (1, out_dim)
        c = F.normalize(career_embs, dim=1)              # (n_occs, out_dim)
        return (s @ c.T).squeeze(0)                       # (n_occs,)
