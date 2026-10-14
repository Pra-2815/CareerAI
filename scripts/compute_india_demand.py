"""
scripts/compute_india_demand.py
================================
Compute India skill-demand frequency from data/job_postings.csv (and any local
.txt files in data/job_descriptions/).

For each KG technology/skill, computes the share of postings that mention it,
per career:
    frequency = (count of postings in career mentioning skill) / (total postings in career)

Saves to:
    data/india_demand_weights.csv
Columns:
    entity, career, frequency, source ("sample postings" or "imported")
"""

import os
import re
import sys
import pandas as pd

# Project root
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA_DIR = os.path.join(ROOT, "data")
POSTINGS_CSV = os.path.join(DATA_DIR, "job_postings.csv")
JD_DIR = os.path.join(DATA_DIR, "job_descriptions")
OUT_CSV = os.path.join(DATA_DIR, "india_demand_weights.csv")


def compute_demand_weights(save: bool = True) -> pd.DataFrame:
    """Compute skill-demand frequency per (entity, career)."""
    from kg import get_kg, _norm
    from resume_parser import extract_skills

    kg = get_kg()
    postings = []

    # 1. Load job_postings.csv
    if os.path.exists(POSTINGS_CSV):
        df_p = pd.read_csv(POSTINGS_CSV).fillna("")
        for _, r in df_p.iterrows():
            car = str(r.get("career", "")).strip()
            if not car:
                continue
            skills_str = str(r.get("skills", ""))
            desc_str = str(r.get("description", ""))
            src_col = str(r.get("source", "")).lower()
            src_type = "imported" if src_col and src_col != "sample" else "sample postings"
            postings.append({
                "career": car,
                "skills": skills_str,
                "description": desc_str,
                "source": src_type,
            })

    # 2. Load imported .txt files from data/job_descriptions/
    if os.path.isdir(JD_DIR):
        for fname in sorted(os.listdir(JD_DIR)):
            if not fname.lower().endswith(".txt"):
                continue
            fpath = os.path.join(JD_DIR, fname)
            try:
                with open(fpath, encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
                # Determine career from header or filename
                car = ""
                for line in content.splitlines()[:5]:
                    m = re.match(r"^\s*(?:career|role|occupation)\s*[:\-=]\s*(.+)$", line, re.I)
                    if m:
                        candidate = m.group(1).strip()
                        if candidate in kg.occupations:
                            car = candidate
                            break
                if not car:
                    # Try matching filename against occupations
                    fn_norm = _norm(os.path.splitext(fname)[0])
                    for occ in kg.occupations:
                        if _norm(occ) in fn_norm or fn_norm in _norm(occ):
                            car = occ
                            break
                if car:
                    postings.append({
                        "career": car,
                        "skills": "",
                        "description": content,
                        "source": "imported",
                    })
            except Exception:
                pass

    if not postings:
        # Return empty DataFrame with required schema
        empty_df = pd.DataFrame(columns=["entity", "career", "frequency", "source"])
        if save:
            empty_df.to_csv(OUT_CSV, index=False)
        return empty_df

    # Group postings by career
    from collections import defaultdict
    career_postings = defaultdict(list)
    career_sources = defaultdict(set)
    for p in postings:
        career_postings[p["career"]].append(p)
        career_sources[p["career"]].add(p["source"])

    rows = []

    for car, plist in career_postings.items():
        n_car = len(plist)
        # Determine aggregate source label for this career
        src_label = "imported" if "imported" in career_sources[car] else "sample postings"

        # Track which entities are mentioned in each posting of this career
        mention_counts = defaultdict(int)

        for p in plist:
            full_text = f"{p['skills']} {p['description']}"
            mentioned_keys = set()

            # A) Resolve comma/semicolon tokens from skills field
            if p["skills"]:
                toks = [t.strip() for t in re.split(r"[,;]", p["skills"]) if t.strip()]
                res = kg.resolve_skills(toks)
                mentioned_keys.update(res["direct"].keys())
                mentioned_keys.update(res["concept"].keys())

            # B) Extract skills from full text using regex scan
            scanned = extract_skills(full_text)
            if scanned:
                res_scan = kg.resolve_skills(scanned)
                mentioned_keys.update(res_scan["direct"].keys())

            # C) Check direct appearance of career-relevant KG technologies and skills
            if car in kg.tech:
                for tech_name in kg.tech[car]:
                    key = f"tech:{tech_name}"
                    if key in mentioned_keys:
                        continue
                    # Word boundary search for tech_name or its normalized alias
                    pattern = r"(?<![A-Za-z0-9+#.-])" + re.escape(tech_name) + r"(?![A-Za-z0-9+#.-])"
                    if re.search(pattern, full_text, re.I):
                        mentioned_keys.add(key)

            if car in kg.skills:
                for skill_name in kg.skills[car]:
                    key = f"skill:{skill_name}"
                    if key in mentioned_keys:
                        continue
                    pattern = r"(?<![A-Za-z0-9+#.-])" + re.escape(skill_name) + r"(?![A-Za-z0-9+#.-])"
                    if re.search(pattern, full_text, re.I):
                        mentioned_keys.add(key)

            for key in mentioned_keys:
                mention_counts[key] += 1

        for key, count in mention_counts.items():
            freq = round(count / n_car, 4)
            rows.append({
                "entity": key,
                "career": car,
                "frequency": freq,
                "source": src_label,
            })

    # Sort rows for determinism: career, frequency desc, entity
    rows.sort(key=lambda r: (r["career"], -r["frequency"], r["entity"]))
    df_out = pd.DataFrame(rows)
    if save:
        os.makedirs(DATA_DIR, exist_ok=True)
        df_out.to_csv(OUT_CSV, index=False)
        print(f"Saved {len(df_out)} demand weights to {OUT_CSV}")
    return df_out


if __name__ == "__main__":
    df = compute_demand_weights(save=True)
    print("Done. Sample rows:")
    print(df.head(10))
