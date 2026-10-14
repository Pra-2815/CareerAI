"""
models/synthetic_data.py
========================
Generates ~300 SYNTHETIC student records from the CareerAI Knowledge Graph.

Each student has:
  - A primary target career (sampled uniformly over the 24 occupations)
  - Skills sampled from that career's KG profile (weighted by importance, with random drops)
  - Noise skills from 1-2 other careers

Interaction rows:
  - Primary career → positive
  - 1-2 secondary careers (highest KG-profile overlap) → positive

All output is labelled  data_source="SYNTHETIC"  in every file and column.

Output:
  data/synthetic_students.csv
    columns: student_id, skills, target_career, data_source
  data/synthetic_interactions.csv
    columns: student_id, career, label, data_source

Usage:
  python -m models.synthetic_data        # regenerate
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── project root ──────────────────────────────────────────────────────────────
HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))

from kg import get_kg  # noqa: E402

DATA_DIR = HERE / "data"
SEED = 42
N_STUDENTS = 300
SKILLS_PER_STUDENT_MIN = 5
SKILLS_PER_STUDENT_MAX = 18
NOISE_CAREERS = 2           # how many other careers to draw noise skills from
NOISE_FRAC = 0.20           # fraction of student skills that are noise
DROP_FRAC = 0.30            # fraction of primary skills randomly dropped


def _profile_vec(kg, occ):
    """Return {entity_key: weight} for an occupation (sorted list form for reproducibility)."""
    return kg.career_profile(occ)


def _overlap(prof_a, prof_b):
    """Cosine-like overlap between two career profile dicts."""
    keys = set(prof_a) | set(prof_b)
    if not keys:
        return 0.0
    dot = sum(prof_a.get(k, 0) * prof_b.get(k, 0) for k in keys)
    na = np.sqrt(sum(v ** 2 for v in prof_a.values()))
    nb = np.sqrt(sum(v ** 2 for v in prof_b.values()))
    return dot / (na * nb + 1e-12)


def generate(seed: int = SEED, n: int = N_STUDENTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (students_df, interactions_df), both labelled SYNTHETIC.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    kg = get_kg()
    occs = kg.occupations                      # list of 24 career names
    profiles = {occ: _profile_vec(kg, occ) for occ in occs}

    # Pre-compute pairwise overlaps to find secondary positives efficiently
    overlap_cache = {}
    for i, a in enumerate(occs):
        for b in occs:
            if a != b:
                overlap_cache[(a, b)] = _overlap(profiles[a], profiles[b])

    students = []
    interactions = []

    for idx in range(n):
        sid = f"SYNTHETIC_S{idx:04d}"
        primary = rng.choice(occs)
        prof = profiles[primary]

        if not prof:
            # Edge case: empty profile → skip, use a simple placeholder
            students.append({"student_id": sid, "skills": "", "target_career": primary,
                              "data_source": "SYNTHETIC"})
            interactions.append({"student_id": sid, "career": primary, "label": 1,
                                  "data_source": "SYNTHETIC"})
            continue

        # Sample primary skills (weighted by importance)
        keys = list(prof.keys())
        weights = np.array([prof[k] for k in keys], dtype=float)
        weights /= weights.sum()

        n_primary = rng.randint(SKILLS_PER_STUDENT_MIN, SKILLS_PER_STUDENT_MAX)
        n_primary = min(n_primary, len(keys))

        chosen_idx = np_rng.choice(len(keys), size=n_primary, replace=False, p=weights)
        chosen = [keys[i] for i in chosen_idx]

        # Random drops (simulate incomplete resumes)
        n_drop = int(len(chosen) * DROP_FRAC)
        if n_drop > 0:
            drop_idx = rng.sample(range(len(chosen)), min(n_drop, len(chosen) - 1))
            chosen = [c for i, c in enumerate(chosen) if i not in drop_idx]

        skill_set = set(chosen)

        # Noise from 1-2 other careers
        other_occs = [o for o in occs if o != primary]
        n_noise_careers = rng.randint(1, NOISE_CAREERS)
        noise_src = rng.sample(other_occs, n_noise_careers)
        n_noise = max(1, int(len(skill_set) * NOISE_FRAC))
        for noise_occ in noise_src:
            noise_prof = profiles[noise_occ]
            if not noise_prof:
                continue
            nk = list(noise_prof.keys())
            nw = np.array([noise_prof[k] for k in nk], dtype=float)
            nw /= nw.sum()
            pick = min(max(1, n_noise // n_noise_careers), len(nk))
            ni = np_rng.choice(len(nk), size=pick, replace=False, p=nw)
            skill_set.update(nk[j] for j in ni)

        # Encode as semicolon-separated entity keys
        skills_str = ";".join(sorted(skill_set))

        students.append({
            "student_id": sid,
            "skills": skills_str,
            "target_career": primary,
            "data_source": "SYNTHETIC",
        })

        # Interactions: primary = positive
        interactions.append({"student_id": sid, "career": primary, "label": 1,
                              "data_source": "SYNTHETIC"})

        # Secondary positives: top-1 or top-2 most similar careers to the primary
        ranked = sorted(
            [(o, overlap_cache[(primary, o)]) for o in occs if o != primary],
            key=lambda x: -x[1]
        )
        n_sec = rng.randint(1, 2)
        for sec_occ, _ in ranked[:n_sec]:
            interactions.append({"student_id": sid, "career": sec_occ, "label": 1,
                                  "data_source": "SYNTHETIC"})

    students_df = pd.DataFrame(students)
    interactions_df = pd.DataFrame(interactions)
    return students_df, interactions_df


def save(students_df: pd.DataFrame, interactions_df: pd.DataFrame):
    DATA_DIR.mkdir(exist_ok=True)
    out_s = DATA_DIR / "synthetic_students.csv"
    out_i = DATA_DIR / "synthetic_interactions.csv"
    students_df.to_csv(out_s, index=False)
    interactions_df.to_csv(out_i, index=False)
    print(f"[SYNTHETIC] Saved {len(students_df)} students  → {out_s}")
    print(f"[SYNTHETIC] Saved {len(interactions_df)} interactions → {out_i}")


if __name__ == "__main__":
    s, i = generate()
    save(s, i)
    print(s.head())
    print(i.head())
