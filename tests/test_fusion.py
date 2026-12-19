"""
tests/test_fusion.py
====================
Pytest suite for hybrid recommender fusion (GCN + GMF):
  - Correct schema and ranking output from rank_careers_fused()
  - Normalisation of scores in [0.0, 1.0]
  - Alpha weighting behavior (pure GCN vs pure GMF vs hybrid)
  - top_k limiting and ordering
  - Graceful fallback when checkpoints are missing or invalid
"""

import pytest
from kg import get_kg
from recommender import rank_careers_fused, _load_fused_models


@pytest.fixture(scope="module")
def kg():
    return get_kg()


@pytest.fixture(scope="module")
def sample_svec(kg):
    return kg.student_vector(kg.resolve_skills(["Python", "SQL", "scikit-learn", "pandas"]))


def test_rank_careers_fused_schema(sample_svec):
    """Verify that rank_careers_fused returns expected keys and correct types."""
    recs = rank_careers_fused(sample_svec, top_k=3, alpha=0.6)
    assert len(recs) == 3

    required_keys = {
        "career", "rank", "match_score", "content_score", "graph_score",
        "gcn_score", "gmf_score", "final_score", "mode", "demand_source",
        "readiness", "n_matched", "india_demand"
    }

    for idx, r in enumerate(recs, 1):
        assert required_keys.issubset(set(r.keys())), f"Missing keys in recommendation: {r}"
        assert r["rank"] == idx


def test_rank_careers_fused_scores_normalized(sample_svec):
    """Verify that all scores are min-max normalized between 0.0 and 1.0."""
    recs = rank_careers_fused(sample_svec, top_k=None, alpha=0.45)
    assert len(recs) >= 24  # all KG IT occupations (34 in Phase 2)

    for r in recs:
        for score_key in ["match_score", "gcn_score", "gmf_score", "final_score"]:
            val = r[score_key]
            assert 0.0 <= val <= 1.0, f"{score_key} value {val} out of bounds [0, 1]"


def test_rank_careers_fused_alpha_extremes(sample_svec):
    """Test pure GCN (alpha=1.0) vs pure GMF (alpha=0.0)."""
    pure_gcn = rank_careers_fused(sample_svec, top_k=None, alpha=1.0)
    pure_gmf = rank_careers_fused(sample_svec, top_k=None, alpha=0.0)

    # For pure GCN, final_score should equal gcn_score
    for r in pure_gcn:
        assert round(r["final_score"], 4) == round(r["gcn_score"], 4)

    # For pure GMF, final_score should equal gmf_score
    for r in pure_gmf:
        assert round(r["final_score"], 4) == round(r["gmf_score"], 4)

    # Model scores should differentiate (not identical rankings)
    gcn_ranks = [r["career"] for r in pure_gcn[:5]]
    gmf_ranks = [r["career"] for r in pure_gmf[:5]]
    assert gcn_ranks != gmf_ranks or any(
        round(r1["final_score"], 4) != round(r2["final_score"], 4)
        for r1, r2 in zip(pure_gcn, pure_gmf)
    )


def test_rank_careers_fused_top_k(sample_svec):
    """Verify that top_k restricts the output length and maintains score ordering."""
    for k in [1, 3, 5]:
        recs = rank_careers_fused(sample_svec, top_k=k, alpha=0.6)
        assert len(recs) == k

        # Scores must be non-increasing
        scores = [r["match_score"] for r in recs]
        assert scores == sorted(scores, reverse=True)


def test_rank_careers_fused_fallback(sample_svec, monkeypatch):
    """Verify rank_careers_fused falls back to baseline if models fail to load."""
    # Force _load_fused_models to simulate unavailable checkpoints
    monkeypatch.setattr(
        "recommender._load_fused_models",
        lambda: {"ok": False, "mode": "Baseline (not trained)", "gcn_model": None, "gmf_model": None, "graph_data": None}
    )

    recs = rank_careers_fused(sample_svec, top_k=3, alpha=0.6)
    assert len(recs) == 3
    for r in recs:
        assert r["mode"] == "Baseline (not trained)"
        assert "final_score" in r
