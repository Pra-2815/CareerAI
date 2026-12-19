"""
evaluation/evaluate_recommendations.py
=======================================
Evaluate Precision@K, Recall@K, and NDCG@K on held-out synthetic students
from models/ (data/synthetic_students.csv, data/synthetic_interactions.csv).

[!] CRITICAL NOTICE:
    Real student career outcome labels are unavailable in this domain.
    All evaluations are conducted strictly on synthetic student profiles and
    synthetic interactions. These numbers measure algorithmic consistency
    and model ranking convergence on synthetic data; they do NOT measure
    real-world human career guidance accuracy.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from kg import get_kg
from models.train import (
    load_or_generate,
    split_students,
    build_relevant_matrix,
    precision_recall_ndcg_at_k,
    score_gcn_for_students,
    score_gmf_for_students,
    SEED,
    TOP_K,
    FUSION_ALPHA,
)
from models.gcn_model import GCNModel, build_graph_data, BACKEND
from models.gmf_model import GMFModel


DISCLAIMER = """
================================================================================
NOTICE: REAL LABELS ARE UNAVAILABLE
--------------------------------------------------------------------------------
Real student career outcome labels are unavailable.
All evaluation metrics reported below are computed strictly on the held-out
test split of SYNTHETIC students from models/ (data/synthetic_students.csv
and data/synthetic_interactions.csv).
These metrics reflect algorithmic ranking consistency and convergence on the
O*NET knowledge graph, NOT real-world career counselling accuracy.
================================================================================
"""


def load_trained_models(kg, graph_data):
    """Load GCN and GMF checkpoints from models/checkpoints."""
    ckpt_dir = HERE / "models" / "checkpoints"
    gcn_path = ckpt_dir / "gcn.pt"
    gmf_path = ckpt_dir / "gmf.pt"

    if not gcn_path.exists() or not gmf_path.exists():
        raise FileNotFoundError(
            f"Checkpoints missing in {ckpt_dir}. Please train models first using 'python -m models.train'."
        )

    # 1. Load GCN
    gcn_ckpt = torch.load(gcn_path, map_location="cpu", weights_only=False)
    gcn_model = GCNModel(
        graph_data,
        hidden_dim=gcn_ckpt.get("hidden_dim", 64),
        out_dim=gcn_ckpt.get("out_dim", 32),
        dropout=gcn_ckpt.get("dropout", 0.2),
    )
    gcn_model.load_state_dict(gcn_ckpt["model_state"])
    gcn_model.eval()

    # 2. Load GMF
    gmf_ckpt = torch.load(gmf_path, map_location="cpu", weights_only=False)
    gmf_model = GMFModel(
        n_ents=gmf_ckpt.get("n_ents", len(kg.entities)),
        n_occs=gmf_ckpt.get("n_occs", len(kg.occupations)),
        emb_dim=gmf_ckpt.get("emb_dim", 32),
        dropout=gmf_ckpt.get("dropout", 0.2),
    )
    gmf_model.load_state_dict(gmf_ckpt["model_state"])
    gmf_model.eval()

    return gcn_model, gmf_model, gcn_ckpt.get("out_dim", 32)


def evaluate_recommendations(k_values: list[int] = None, alpha: float = FUSION_ALPHA) -> dict:
    """
    Run evaluation on the held-out 15% synthetic student split.
    Returns dictionary containing Precision@K, Recall@K, and NDCG@K for each model.
    """
    if k_values is None:
        k_values = [1, 3, 5]

    print(DISCLAIMER)

    # 1. Load synthetic data
    students_df, interactions_df = load_or_generate()
    train_ids, val_ids, test_ids = split_students(students_df["student_id"].tolist(), seed=SEED)
    test_df = students_df[students_df["student_id"].isin(test_ids)].reset_index(drop=True)
    test_ix = interactions_df[interactions_df["student_id"].isin(test_ids)]

    print(f"[DATA] Total Synthetic Students: {len(students_df)} (Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_df)})")
    print(f"[DATA] Test Interactions: {len(test_ix)} interactions across {len(test_df)} students")

    kg = get_kg()
    occ_to_idx = {o: i for i, o in enumerate(kg.occupations)}

    # 2. Ground-truth relevant matrix for test students
    test_student_ids = list(test_df["student_id"])
    relevant_test = build_relevant_matrix(test_student_ids, test_ix, occ_to_idx)

    # 3. Load checkpoints
    graph_data = build_graph_data(kg)
    gcn_model, gmf_model, gcn_out = load_trained_models(kg, graph_data)

    # 4. Generate scores on held-out test students
    gcn_scores = score_gcn_for_students(gcn_model, test_df, graph_data, gcn_out)
    gmf_scores = score_gmf_for_students(gmf_model, test_df, kg)
    fused_scores = alpha * gcn_scores + (1.0 - alpha) * gmf_scores

    results = {
        "disclaimer": "Real labels are unavailable. Evaluated on synthetic held-out students.",
        "n_test_students": len(test_df),
        "alpha": alpha,
        "metrics": {},
    }

    print("\n" + "=" * 70)
    print(f"{'Model':<12} | {'K':<3} | {'Precision@K':<12} | {'Recall@K':<12} | {'NDCG@K':<12}")
    print("-" * 70)

    for k in k_values:
        p_gcn, r_gcn, n_gcn = precision_recall_ndcg_at_k(gcn_scores, relevant_test, k=k)
        p_gmf, r_gmf, n_gmf = precision_recall_ndcg_at_k(gmf_scores, relevant_test, k=k)
        p_fus, r_fus, n_fus = precision_recall_ndcg_at_k(fused_scores, relevant_test, k=k)

        results["metrics"][f"k={k}"] = {
            "gcn": {"precision": round(p_gcn, 4), "recall": round(r_gcn, 4), "ndcg": round(n_gcn, 4)},
            "gmf": {"precision": round(p_gmf, 4), "recall": round(r_gmf, 4), "ndcg": round(n_gmf, 4)},
            "fused": {"precision": round(p_fus, 4), "recall": round(r_fus, 4), "ndcg": round(n_fus, 4)},
        }

        print(f"{'GCN':<12} | {k:<3} | {p_gcn:<12.4f} | {r_gcn:<12.4f} | {n_gcn:<12.4f}")
        print(f"{'GMF':<12} | {k:<3} | {p_gmf:<12.4f} | {r_gmf:<12.4f} | {n_gmf:<12.4f}")
        print(f"{'FUSED':<12} | {k:<3} | {p_fus:<12.4f} | {r_fus:<12.4f} | {n_fus:<12.4f}")
        if k != k_values[-1]:
            print("-" * 70)

    print("=" * 70 + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate career recommendations on held-out synthetic students.")
    parser.add_argument("--k", type=int, default=3, help="Primary Top-K value (default: 3)")
    parser.add_argument("--alpha", type=float, default=FUSION_ALPHA, help="Fusion weight alpha (default: 0.6)")
    args = parser.parse_args()

    ks = sorted(list({1, args.k, 5}))
    evaluate_recommendations(k_values=ks, alpha=args.alpha)
