"""
evaluate.py - Real-posting pseudo-student evaluation & ablation benchmark for CareerAI.

Builds 300 pseudo-student profiles from real Indian job postings (data/job_postings.csv):
drops 30-50% of a posting's skills, adds 1-2 noise skills, uses the posting's career
as ground truth, and evaluates:
  1. content only
  2. graph only
  3. demand only
  4. content + graph
  5. full fusion

Saves:
  - results/eval.csv
  - results/ablation.png
  - results/summary.json
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "careerai_mpl"))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kg import get_kg
from recommender import _model, rank_careers_fused
from resume_parser import extract_skills

RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def build_pseudo_students(n_samples: int = 300, seed: int = 42) -> list[dict]:
    """Create pseudo-student profiles by masking 30-50% of real posting skills + 1-2 noise skills."""
    kg = get_kg()
    rng = np.random.default_rng(seed)
    postings_path = HERE / "data" / "job_postings.csv"
    df = pd.read_csv(postings_path).fillna("")
    vocab = kg.vocabulary()

    candidates = []
    for _, row in df.iterrows():
        car = str(row.get("career", "")).strip()
        if car not in kg.occ_info:
            continue
        raw_txt = f"{row.get('title', '')} {row.get('skills', '')} {str(row.get('description', ''))[:300]}"
        found = extract_skills(raw_txt)
        res = kg.resolve_skills(found)
        ents = sorted(set(res["direct"]))
        if len(ents) < 3:
            continue
        candidates.append((car, ents))

    rng.shuffle(candidates)
    profiles = []
    for car, ents in candidates:
        if len(profiles) >= n_samples:
            break
        drop_frac = float(rng.uniform(0.30, 0.50))
        keep_n = max(2, int(round(len(ents) * (1.0 - drop_frac))))
        kept = list(rng.choice(ents, size=min(keep_n, len(ents)), replace=False))
        # Add 1-2 noise skills
        n_noise = int(rng.integers(1, 3))
        noise_names = list(rng.choice(vocab, size=n_noise, replace=False))
        noise_res = kg.resolve_skills(noise_names)
        svec = {k: 1.0 for k in kept}
        for k in noise_res["direct"]:
            svec.setdefault(k, 1.0)
        profiles.append({"career": car, "svec": svec})
    return profiles


def _metrics_for_scores(scores_list: list[np.ndarray], labels: list[int]) -> dict:
    p1, p3, p5, r5, mrr, ndcg5 = [], [], [], [], [], []
    for scores, lbl in zip(scores_list, labels):
        order = np.argsort(-scores)
        rank_pos = int(np.where(order == lbl)[0][0]) + 1  # 1-indexed
        p1.append(1.0 if rank_pos <= 1 else 0.0)
        p3.append((1.0 / 3.0) if rank_pos <= 3 else 0.0)
        p5.append((1.0 / 5.0) if rank_pos <= 5 else 0.0)
        r5.append(1.0 if rank_pos <= 5 else 0.0)
        mrr.append(1.0 / rank_pos)
        ndcg5.append((1.0 / np.log2(rank_pos + 1)) if rank_pos <= 5 else 0.0)
    return {
        "Precision@1": round(float(np.mean(p1)), 4),
        "Precision@3": round(float(np.mean(p3)), 4),
        "Precision@5": round(float(np.mean(p5)), 4),
        "Recall@5": round(float(np.mean(r5)), 4),
        "MRR": round(float(np.mean(mrr)), 4),
        "NDCG@5": round(float(np.mean(ndcg5)), 4),
    }


def run_evaluation(n_samples: int = 300) -> pd.DataFrame:
    kg = get_kg()
    occ_to_idx = {o: i for i, o in enumerate(kg.occupations)}
    profiles = build_pseudo_students(n_samples=n_samples)
    labels = [occ_to_idx[p["career"]] for p in profiles]

    m = _model(beta=0.5)
    dem_vec = np.array([kg.occ_info[o]["india_demand"] for o in kg.occupations], dtype=float)

    variants = {
        "Content only": [],
        "Graph only": [],
        "Demand only": [],
        "Content + Graph": [],
        "Full Fusion": [],
    }

    for p in profiles:
        x = m.student_to_array(p["svec"])
        c_raw = m.content_scores(x)
        c_norm = c_raw / max(float(c_raw.max()), 1e-9)
        g_norm = m.graph_scores(x)
        cg = 0.60 * c_norm + 0.40 * g_norm

        fused_recs = rank_careers_fused(p["svec"], top_k=None, alpha=0.45, w_demand=0.25, beta=0.5)
        f_vec = np.zeros(len(kg.occupations), dtype=float)
        for rec in fused_recs:
            f_vec[occ_to_idx[rec["career"]]] = float(rec.get("final_score", rec["match_score"]))

        variants["Content only"].append(c_norm)
        variants["Graph only"].append(g_norm)
        variants["Demand only"].append(dem_vec)
        variants["Content + Graph"].append(cg)
        variants["Full Fusion"].append(f_vec)

    rows = []
    for name, slist in variants.items():
        met = _metrics_for_scores(slist, labels)
        rows.append({"Variant": name, **met})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "eval.csv", index=False)

    # Save ablation chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        x_pos = np.arange(len(df))
        w = 0.25
        ax.bar(x_pos - w, df["Recall@5"], width=w, label="Recall@5", color="#2563EB")
        ax.bar(x_pos, df["MRR"], width=w, label="MRR", color="#7C3AED")
        ax.bar(x_pos + w, df["NDCG@5"], width=w, label="NDCG@5", color="#16A34A")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(df["Variant"], rotation=15, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Score")
        ax.set_title("CareerAI Ablation Study (300 Real-Posting Pseudo-Profiles)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "ablation.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass

    # Save friendly summary for About tab
    full_row = df[df["Variant"] == "Full Fusion"].iloc[0]
    top3_pct = round(float(full_row["Precision@3"]) * 3.0 * 100.0, 1)
    top5_pct = round(float(full_row["Recall@5"]) * 100.0, 1)
    summary = {
        "n_profiles": len(profiles),
        "top3_hit_pct": top3_pct,
        "top5_hit_pct": top5_pct,
        "mrr": float(full_row["MRR"]),
        "ndcg5": float(full_row["NDCG@5"]),
    }
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(df.to_string(index=False))
    print(f"\nSaved {RESULTS_DIR / 'eval.csv'} and {RESULTS_DIR / 'ablation.png'}")
    return df


if __name__ == "__main__":
    run_evaluation(300)
