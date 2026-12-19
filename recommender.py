"""
recommender.py - Knowledge-Graph based career recommendation (prototype of GCN + GMF).

Score(student, career) = W_CONTENT * content + W_GRAPH * graph + W_DEMAND * india_demand

  content : IDF-weighted cosine similarity between the student's skill vector and the career's
            profile in the Knowledge Graph (technologies flagged Hot/In-Demand by O*NET, skills,
            knowledge).  Rare, discriminating technologies (TensorFlow) count more than
            ubiquitous ones (Python, Excel).
  graph   : GCN-style propagation over the KG.  The student's skills are propagated along the
            symmetric-normalised adjacency  A_hat = D_o^-1/2 W D_e^-1/2  for K = 3 hops
            (student -> skills -> careers -> related skills -> careers).  It is the same
            normalised message passing a GCN layer uses, but parameter-free (SGC / APPNP style),
            so no training data is required for the prototype.  It helps students with few skills
            because evidence flows to *related* careers.
  demand  : India demand prior (0-1).  Stand-in for the GMF student-career interaction term
            of the final system (currently a manual estimate - see data/occupations.csv).

The final system replaces content+graph with a trained GCN and the demand prior with a trained
GMF; the output format of rank_careers() stays the same.

rank_careers_fused() uses the trained GCN+GMF checkpoints when available, falling back to
rank_careers() transparently if the checkpoints are missing or broken.
"""

import os
import sys
from pathlib import Path

import numpy as np

from kg import get_kg

# Default fusion weights (sum = 1).  W_DEMAND can be changed live from the UI.
W_CONTENT = 0.45
W_GRAPH = 0.30
W_DEMAND = 0.25

COSINE_FULL_MARKS = 0.45     # cosine at/above this counts as a "perfect" content match (=1.0)
GRAPH_ALPHA = 0.50           # share of the 3-hop signal mixed in with the 1-hop signal
PIVOT_SLOPE = 0.5            # 0 = ignore career-profile size, 1 = plain cosine
EVIDENCE_SKILLS = 5.0        # #recognised skills at which evidence is considered sufficient


class _Model:
    """Pre-computed matrices (built once per beta)."""

    def __init__(self, beta: float = 0.5):
        kg = get_kg()
        self.kg = kg
        self.beta = beta
        self.occs = kg.occupations
        self.ents = kg.entities
        n_o, n_e = len(self.occs), len(self.ents)

        W = np.zeros((n_o, n_e))
        for i, occ in enumerate(self.occs):
            for key, w in kg.career_profile(occ, beta=beta).items():
                W[i, kg.ent_index[key]] = w
        self.W = W
        self.idf = np.array([kg.idf[e] for e in self.ents])

        d_o = W.sum(axis=1)
        d_e = W.sum(axis=0)
        inv_o = np.where(d_o > 0, 1.0 / np.sqrt(np.maximum(d_o, 1e-12)), 0.0)
        inv_e = np.where(d_e > 0, 1.0 / np.sqrt(np.maximum(d_e, 1e-12)), 0.0)
        self.A_hat = (inv_o[:, None] * W) * inv_e[None, :]      # symmetric normalisation
        self.c_norm = np.linalg.norm(W, axis=1)

    def student_to_array(self, student_vec: dict):
        x = np.zeros(len(self.ents))
        for key, credit in student_vec.items():
            i = self.kg.ent_index.get(key)
            if i is not None:
                x[i] = credit
        return x

    def content_scores(self, x):
        """IDF-weighted cosine with PIVOTED length normalisation (Singhal et al., 1996):
        careers with huge technology lists (Software Developers: 400+) would otherwise be
        penalised, and careers with tiny lists (Electronics Engineers) over-rewarded."""
        s = x * self.idf
        ns = np.linalg.norm(s)
        if ns == 0:
            return np.zeros(len(self.occs))
        dots = self.W @ s
        pivot = self.c_norm.mean()
        norm_c = (1 - PIVOT_SLOPE) * pivot + PIVOT_SLOPE * self.c_norm
        denom = norm_c * ns
        return np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)

    def graph_scores(self, x):
        h1 = self.A_hat @ x                       # hop 1: student skills -> careers
        if not np.any(h1):
            return np.zeros(len(self.occs))
        e2 = self.A_hat.T @ h1                    # hop 2: careers -> related skills
        h3 = self.A_hat @ e2                      # hop 3: related skills -> careers
        h1n = h1 / h1.max()
        h3n = h3 / h3.max() if h3.max() > 0 else h3
        g = (1 - GRAPH_ALPHA) * h1n + GRAPH_ALPHA * h3n
        # scale by evidence: a single matched skill must not look like a perfect graph match
        evidence = min(1.0, float(np.count_nonzero(x)) / EVIDENCE_SKILLS)
        return (g / g.max()) * evidence


_MODELS: dict[float, _Model] = {}


def _model(beta: float = 0.5) -> _Model:
    if beta not in _MODELS:
        _MODELS[beta] = _Model(beta=beta)
    return _MODELS[beta]


def rank_careers(student_vec: dict, top_k: int = 3, w_demand: float = W_DEMAND, beta: float = 0.5):
    """
    Rank all careers for a student.

    Args:
        student_vec: {entity_key: credit} from kg.student_vector(kg.resolve_skills(...))
        top_k      : number of careers to return (None = all)
        w_demand   : weight of the India-demand prior; the remaining weight is split between
                     content and graph in the default 45:30 ratio.
        beta       : skill-demand reweighting factor (default 0.5; 0 = manual prior fallback)

    Returns: list of dicts
        {rank, career, match_score, content_score, graph_score, cosine_raw, india_demand,
         demand_source, readiness, n_matched}
    """
    m = _model(beta)
    kg = m.kg
    w_demand = float(min(max(w_demand, 0.0), 0.6))
    rest = 1.0 - w_demand
    w_c = rest * W_CONTENT / (W_CONTENT + W_GRAPH)
    w_g = rest * W_GRAPH / (W_CONTENT + W_GRAPH)

    x = m.student_to_array(student_vec)
    cos = m.content_scores(x)
    evidence = min(1.0, float(np.count_nonzero(x)) / EVIDENCE_SKILLS)
    content = np.clip(cos / COSINE_FULL_MARKS, 0.0, 1.0) * evidence
    graph = m.graph_scores(x)

    results = []
    for i, occ in enumerate(m.occs):
        demand = kg.occ_info[occ]["india_demand"]
        score = w_c * content[i] + w_g * graph[i] + w_demand * demand
        results.append({
            "career": occ,
            "match_score": float(round(score, 4)),
            "content_score": float(round(content[i], 4)),
            "graph_score": float(round(graph[i], 4)),
            "cosine_raw": float(round(cos[i], 4)),
            "india_demand": demand,
            "demand_source": kg.demand_source,
            "beta": beta,
            "readiness": kg.readiness(occ, student_vec),
            "n_matched": len(kg.matched_entities(occ, student_vec)),
            "weights": {"content": round(w_c, 3), "graph": round(w_g, 3), "demand": round(w_demand, 3)},
        })
    results.sort(key=lambda r: (-r["match_score"], r["career"]))
    for i, r in enumerate(results):
        r["rank"] = i + 1
    return results if top_k is None else results[:top_k]


def get_skill_gap(student_vec: dict, career: str, n: int = 8):
    return get_kg().skill_gap(career, student_vec, n=n)


def get_matched_skills(student_vec: dict, career: str):
    return get_kg().matched_entities(career, student_vec)


# ---------------------------------------------------------------------------
# Trained GCN + GMF fusion
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_CKPT_DIR = _HERE / "models" / "checkpoints"

# Module-level cache for loaded model objects so checkpoints are read once.
_FUSED_CACHE: dict = {}   # keys: "gcn", "gmf", "graph_data", "ok", "mode"


def _minmax(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise an array to [0, 1].  Returns zeros if range is 0."""
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _load_fused_models() -> dict:
    """Load GCN + GMF checkpoints once; cache result in _FUSED_CACHE.

    Returns a dict with keys:
        ok         : bool  – True if models loaded successfully
        mode       : str   – human-readable label
        gcn_model  : GCNModel | None
        gmf_model  : GMFModel | None
        graph_data : GraphData | None
    """
    global _FUSED_CACHE
    if _FUSED_CACHE:
        return _FUSED_CACHE

    gcn_path = _CKPT_DIR / "gcn.pt"
    gmf_path = _CKPT_DIR / "gmf.pt"

    if not gcn_path.exists() or not gmf_path.exists():
        _FUSED_CACHE = {"ok": False, "mode": "Baseline (not trained)",
                        "gcn_model": None, "gmf_model": None, "graph_data": None}
        return _FUSED_CACHE

    try:
        import torch
        # Add models package to path so imports work regardless of cwd
        _models_parent = str(_HERE)
        if _models_parent not in sys.path:
            sys.path.insert(0, _models_parent)

        from models.gcn_model import GCNModel, build_graph_data
        from models.gmf_model import GMFModel

        kg = get_kg()

        gcn_ck = torch.load(str(gcn_path), map_location="cpu", weights_only=True)
        graph_data = build_graph_data(kg)
        gcn_model = GCNModel(
            graph_data,
            hidden_dim=gcn_ck.get("hidden_dim", 64),
            out_dim=gcn_ck.get("out_dim", 32),
            dropout=gcn_ck.get("dropout", 0.2),
        )
        gcn_model.load_state_dict(gcn_ck["model_state"])
        gcn_model.eval()

        gmf_ck = torch.load(str(gmf_path), map_location="cpu", weights_only=True)
        gmf_model = GMFModel(
            n_ents=gmf_ck["n_ents"],
            n_occs=gmf_ck["n_occs"],
            emb_dim=gmf_ck.get("emb_dim", 32),
            dropout=gmf_ck.get("dropout", 0.2),
        )
        gmf_model.load_state_dict(gmf_ck["model_state"])
        gmf_model.eval()

        backend = gcn_ck.get("backend", "torch")
        ds_tag = str(gcn_ck.get("data_source", "REAL"))
        mode_lbl = (
            "GCN + GMF (trained on real Naukri IT profiles)"
            if ds_tag.startswith("REAL")
            else "GCN + GMF (trained on synthetic data)"
        )
        _FUSED_CACHE = {
            "ok": True,
            "mode": mode_lbl,
            "backend": backend,
            "gcn_model": gcn_model,
            "gmf_model": gmf_model,
            "graph_data": graph_data,
        }
    except Exception as exc:  # noqa: BLE001
        _FUSED_CACHE = {
            "ok": False,
            "mode": "Baseline (not trained)",
            "gcn_model": None,
            "gmf_model": None,
            "graph_data": None,
        }
    return _FUSED_CACHE


def rank_careers_fused(
    student_vec: dict,
    top_k: int = 3,
    alpha: float = 0.6,
    w_demand: float = W_DEMAND,
    beta: float = 0.5,
) -> list[dict]:
    """
    Rank careers using trained GCN + GMF models fused with fixed alpha.

    final_score = alpha * gcn_norm + (1 - alpha) * gmf_norm

    Both GCN and GMF scores are min-max normalised across all 24 careers before
    fusion so they are on the same scale.

    Falls back silently to rank_careers() if checkpoints are missing or broken.
    Never crashes the calling app.

    Returns the same dict format as rank_careers() with extra fields:
        gcn_score   : float  normalised GCN score (0-1)
        gmf_score   : float  normalised GMF score (0-1)
        final_score : float  fused score (= match_score)
        mode        : str    which model was used
        demand_source: str   data source of India demand weights
    """
    alpha = float(min(max(alpha, 0.0), 1.0))  # clamp

    cache = _load_fused_models()
    if not cache["ok"]:
        # Fallback: use baseline recommender and annotate
        baseline = rank_careers(student_vec, top_k=top_k, w_demand=w_demand, beta=beta)
        mode = cache["mode"]
        for r in baseline:
            r["gcn_score"] = float(r["content_score"])   # best proxy available
            r["gmf_score"] = float(r["graph_score"])
            r["final_score"] = float(r["match_score"])
            r["mode"] = mode
        return baseline

    try:
        import torch
        import torch.nn.functional as F

        kg = get_kg()
        occ_list = kg.occupations
        gcn_model  = cache["gcn_model"]
        gmf_model  = cache["gmf_model"]
        graph_data = cache["graph_data"]
        out_dim    = gcn_model.out_dim

        # ---- GCN scores (cosine similarity) ---------------------------------
        with torch.no_grad():
            Z = gcn_model.forward()                              # (N_nodes, out_dim)
            career_embs = F.normalize(Z[:graph_data.n_occs], dim=1)  # (n_occs, out_dim)

        skill_keys = list(student_vec.keys())
        node_idxs = [graph_data.node_index[k] for k in skill_keys
                     if k in graph_data.node_index]
        if node_idxs:
            s_emb = Z[node_idxs].mean(dim=0)
        else:
            s_emb = torch.zeros(out_dim)
        s_norm = F.normalize(s_emb.unsqueeze(0), dim=1)
        gcn_raw = (s_norm @ career_embs.T).squeeze(0).cpu().numpy()  # (n_occs,)

        # ---- GMF scores (sigmoid) -------------------------------------------
        from models.gmf_model import build_skill_matrix
        import pandas as pd
        # Build a 1-row DataFrame to reuse the existing helper
        skills_str = ";".join(skill_keys)
        tmp_df = pd.DataFrame([{"student_id": "__tmp__",
                                  "skills": skills_str,
                                  "target_career": "",
                                  "data_source": "SYNTHETIC"}])
        skill_mat, _ = build_skill_matrix(tmp_df, kg)
        with torch.no_grad():
            gmf_raw = gmf_model.score_batch_students(skill_mat)[0].cpu().numpy()  # (n_occs,)

        # ---- Normalise & fuse -----------------------------------------------
        gcn_norm = _minmax(gcn_raw)   # (n_occs,)
        gmf_norm = _minmax(gmf_raw)   # (n_occs,)
        fused = alpha * gcn_norm + (1.0 - alpha) * gmf_norm  # (n_occs,)

        # ---- Build result list (same schema as rank_careers) ----------------
        mode = cache["mode"]
        results = []
        for i, occ in enumerate(occ_list):
            demand = kg.occ_info[occ]["india_demand"]
            results.append({
                "career":      occ,
                "match_score": float(round(fused[i], 4)),
                "content_score": float(round(gcn_norm[i], 4)),  # GCN norm used as primary
                "graph_score": float(round(gmf_norm[i], 4)),    # GMF norm for compat
                "cosine_raw":  float(round(float(gcn_raw[i]), 4)),
                "india_demand": demand,
                "demand_source": kg.demand_source,
                "beta":        beta,
                "readiness":   kg.readiness(occ, student_vec),
                "n_matched":   len(kg.matched_entities(occ, student_vec)),
                "weights":     {"gcn": round(alpha, 3), "gmf": round(1.0 - alpha, 3),
                                "demand": 0.0},
                # Extra fields
                "gcn_score":   float(round(gcn_norm[i], 4)),
                "gmf_score":   float(round(gmf_norm[i], 4)),
                "final_score": float(round(fused[i], 4)),
                "mode":        mode,
            })

        results.sort(key=lambda r: (-r["match_score"], r["career"]))
        for idx, r in enumerate(results):
            r["rank"] = idx + 1
        return results if top_k is None else results[:top_k]

    except Exception as exc:  # noqa: BLE001  – never crash the app
        baseline = rank_careers(student_vec, top_k=top_k, w_demand=w_demand, beta=beta)
        mode = "Baseline (not trained)"
        for r in baseline:
            r["gcn_score"] = float(r["content_score"])
            r["gmf_score"] = float(r["graph_score"])
            r["final_score"] = float(r["match_score"])
            r["mode"] = mode
        return baseline


def reset_fused_cache():
    """Clear the module-level model cache (useful for testing fallback paths)."""
    global _FUSED_CACHE
    _FUSED_CACHE = {}

if __name__ == "__main__":
    kg = get_kg()
    for label, skills in {
        "ML student": ["Python", "TensorFlow", "PyTorch", "scikit-learn", "pandas", "NumPy", "SQL"],
        "Web student": ["HTML", "CSS", "JavaScript", "React", "Node.js", "MongoDB", "Git"],
    }.items():
        vec = kg.student_vector(kg.resolve_skills(skills))
        print(label)
        for r in rank_careers(vec, 3):
            print(f"  #{r['rank']} {r['career']:<48} match={r['match_score']:.2f} "
                  f"content={r['content_score']:.2f} graph={r['graph_score']:.2f}")
