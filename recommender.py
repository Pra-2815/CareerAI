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
"""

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
    """Pre-computed matrices (built once per process)."""

    def __init__(self):
        kg = get_kg()
        self.kg = kg
        self.occs = kg.occupations
        self.ents = kg.entities
        n_o, n_e = len(self.occs), len(self.ents)

        W = np.zeros((n_o, n_e))
        for i, occ in enumerate(self.occs):
            for key, w in kg.career_profile(occ).items():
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


_MODEL = None


def _model() -> _Model:
    global _MODEL
    if _MODEL is None:
        _MODEL = _Model()
    return _MODEL


def rank_careers(student_vec: dict, top_k: int = 3, w_demand: float = W_DEMAND):
    """
    Rank all careers for a student.

    Args:
        student_vec: {entity_key: credit} from kg.student_vector(kg.resolve_skills(...))
        top_k      : number of careers to return (None = all)
        w_demand   : weight of the India-demand prior; the remaining weight is split between
                     content and graph in the default 45:30 ratio.

    Returns: list of dicts
        {rank, career, match_score, content_score, graph_score, cosine_raw, india_demand,
         readiness, n_matched}
    """
    m = _model()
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
