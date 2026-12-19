"""
scripts/train_hybrid_gcn_gmf.py - Train HybridGCNGMF (models/gcn_gmf.py) on
real-posting pseudo-profiles and compare validation Precision@3 against the
current recommender. Saves models/gcn_gmf.pt.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from kg import get_kg
from evaluate import build_pseudo_students
from models.gcn_gmf import HybridGCNGMF, build_dense_adj, DEFAULT_ALPHA
from recommender import rank_careers_fused


def _encode_batch(sv_list: list[dict], ent_index: dict[str, int], pad_idx: int, dropout_p: float = 0.0, rng=None):
    rows = []
    for sv in sv_list:
        idxs = [ent_index[k] for k in sv if k in ent_index]
        if dropout_p > 0 and len(idxs) > 2 and rng is not None:
            keep = [i for i in idxs if rng.random() > dropout_p]
            if keep:
                idxs = keep
        if not idxs:
            idxs = [pad_idx]
        rows.append(idxs)
    max_len = max(len(r) for r in rows)
    mat = np.full((len(rows), max_len), pad_idx, dtype=np.int64)
    mask = np.zeros((len(rows), max_len), dtype=np.float32)
    for r_i, r in enumerate(rows):
        mat[r_i, :len(r)] = r
        if r[0] != pad_idx:
            mask[r_i, :len(r)] = 1.0
    return torch.tensor(mat, dtype=torch.long), torch.tensor(mask, dtype=torch.float32)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    kg = get_kg()
    occ_to_idx = {o: i for i, o in enumerate(kg.occupations)}
    n_occs = len(kg.occupations)
    n_ents = len(kg.entities)

    profiles = build_pseudo_students(n_samples=600, seed=42)
    split = int(len(profiles) * 0.8)
    train_p, val_p = profiles[:split], profiles[split:]

    A_hat, _, _ = build_dense_adj(kg)
    model = HybridGCNGMF(
        n_nodes=n_occs + n_ents,
        n_occs=n_occs,
        n_ents=n_ents,
        A_hat=A_hat,
        emb_dim=32,
        hidden_dim=64,
        dropout=0.2,
        alpha=DEFAULT_ALPHA,
    )
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    bce = nn.BCELoss()

    train_svs = [p["svec"] for p in train_p]
    train_lbls = [occ_to_idx[p["career"]] for p in train_p]
    val_svs = [p["svec"] for p in val_p]
    val_lbls = [occ_to_idx[p["career"]] for p in val_p]

    for epoch in range(1, 51):
        model.train()
        idx_mat, mask = _encode_batch(train_svs, kg.ent_index, n_ents, dropout_p=0.15, rng=rng)
        probs = model.forward_scores(idx_mat, mask)

        # Positive + 4 sampled negatives per row
        targets = torch.zeros_like(probs)
        sample_mask = torch.zeros_like(probs)
        for row_i, lbl in enumerate(train_lbls):
            targets[row_i, lbl] = 1.0
            sample_mask[row_i, lbl] = 1.0
            negs = rng.choice([c for c in range(n_occs) if c != lbl], size=min(4, n_occs - 1), replace=False)
            for n_c in negs:
                sample_mask[row_i, n_c] = 1.0

        loss = bce(probs[sample_mask > 0], targets[sample_mask > 0])
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Evaluate validation Precision@3
    model.eval()
    with torch.no_grad():
        v_idx, v_mask = _encode_batch(val_svs, kg.ent_index, n_ents)
        v_probs = model.forward_scores(v_idx, v_mask).cpu().numpy()

    new_p3_hits = []
    cur_p3_hits = []
    for row_i, p in enumerate(val_p):
        lbl = val_lbls[row_i]
        top3_new = np.argsort(-v_probs[row_i])[:3]
        new_p3_hits.append((1.0 / 3.0) if lbl in top3_new else 0.0)

        cur_top3 = [r["career"] for r in rank_careers_fused(p["svec"], top_k=3, alpha=0.45)]
        cur_p3_hits.append((1.0 / 3.0) if p["career"] in cur_top3 else 0.0)

    new_p3 = float(np.mean(new_p3_hits))
    cur_p3 = float(np.mean(cur_p3_hits))
    won = new_p3 > cur_p3

    out_path = HERE / "models" / "gcn_gmf.pt"
    torch.save({
        "model_state": model.state_dict(),
        "n_nodes": n_occs + n_ents,
        "n_occs": n_occs,
        "n_ents": n_ents,
        "alpha": DEFAULT_ALPHA,
        "val_precision_at_3": round(new_p3, 4),
        "baseline_precision_at_3": round(cur_p3, 4),
        "beat_baseline": won,
    }, out_path)

    print(f"HybridGCNGMF Val Precision@3: {new_p3:.4f} (Hit@3={new_p3*3:.1%})")
    print(f"Current Model Val Precision@3: {cur_p3:.4f} (Hit@3={cur_p3*3:.1%})")
    print(f"Beat current model: {won}  |  Saved: {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
