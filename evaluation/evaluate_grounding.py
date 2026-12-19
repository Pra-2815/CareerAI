"""
evaluation/evaluate_grounding.py
================================
Evaluate grounding fidelity across 10 sample student profiles:
For each profile, generate the career recommendation, skill-gap table,
retrieved evidence, and explanation. Then extract all technical skills
mentioned in the explanation and compute the share that appear in the
skill-gap table or retrieved evidence.
"""

import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from kg import get_kg, _norm
from recommender import rank_careers_fused
from services_gap import skill_gap_table
import rag
import llm
from resume_parser import extract_skills

# 10 realistic, diverse sample profiles representing distinct IT specializations
SAMPLE_PROFILES = [
    {
        "name": "Aarav Sharma",
        "focus": "Machine Learning & Analytics",
        "skills": ["Python", "SQL", "scikit-learn", "pandas", "NumPy", "Tableau"],
    },
    {
        "name": "Priya Patel",
        "focus": "Frontend Development",
        "skills": ["HTML", "CSS", "JavaScript", "React", "Git", "TypeScript"],
    },
    {
        "name": "Rohan Verma",
        "focus": "Backend Engineering",
        "skills": ["Java", "Spring Boot", "SQL", "Docker", "Git", "PostgreSQL"],
    },
    {
        "name": "Ananya Iyer",
        "focus": "Cybersecurity & SOC",
        "skills": ["Linux", "Wireshark", "Kali Linux", "Python", "Splunk", "Metasploit"],
    },
    {
        "name": "Vikram Singh",
        "focus": "Cloud & DevOps",
        "skills": ["Docker", "Kubernetes", "Linux", "AWS", "Git", "Jenkins CI"],
    },
    {
        "name": "Sneha Reddy",
        "focus": "QA & Test Automation",
        "skills": ["Selenium", "Java", "TestNG", "SQL", "Atlassian JIRA", "Postman"],
    },
    {
        "name": "Karthik Nair",
        "focus": "Data Engineering",
        "skills": ["Python", "SQL", "Apache Spark", "Airflow", "Snowflake", "Kafka"],
    },
    {
        "name": "Neha Joshi",
        "focus": "Database Administration",
        "skills": ["Oracle Database", "PostgreSQL", "MySQL", "SQL", "Linux", "Bash"],
    },
    {
        "name": "Rahul Deshmukh",
        "focus": "Embedded Systems",
        "skills": ["C", "C++", "MATLAB", "Python", "Linux"],
    },
    {
        "name": "Pooja Kulkarni",
        "focus": "Full Stack Web",
        "skills": ["JavaScript", "React", "Node.js", "MongoDB", "Express", "HTML", "CSS"],
    },
]


def extract_skills_from_text(text: str, kg) -> set[str]:
    """Extract distinct technical skills mentioned in text using KG vocabulary."""
    found = set()
    scanned = extract_skills(text)
    if scanned:
        res = kg.resolve_skills(scanned)
        for k in res["direct"]:
            found.add(kg.split_key(k)[1])

    # Scan tech vocabulary
    for tech in kg.tech_category:
        if len(tech) <= 2:
            continue
        pattern = r"(?<![A-Za-z0-9+#.-])" + re.escape(tech) + r"(?![A-Za-z0-9+#.-])"
        if re.search(pattern, text, re.IGNORECASE):
            found.add(tech)

    return found


def evaluate_grounding(provider: str = "offline", api_key: str = "") -> dict:
    """
    For 10 sample profiles, compute the share of skills in generated explanations
    that appear in the gap table or retrieved evidence.
    """
    kg = get_kg()
    results = []

    print("\n" + "=" * 85)
    print("EVALUATION: Grounding Fidelity Across 10 Sample Student Profiles")
    print("Definition: Share of skills in explanation supported by gap table or evidence")
    print(f"Explanation Provider: {provider}")
    print("=" * 85)
    print(f"{'Profile':<16} | {'Top Career':<28} | {'Mentioned':<9} | {'Grounded':<8} | {'Share':<7}")
    print("-" * 85)

    all_shares = []

    for p in SAMPLE_PROFILES:
        name = p["name"]
        skills = p["skills"]

        resolved = kg.resolve_skills(skills)
        svec = kg.student_vector(resolved)

        # 1. Rank careers
        ranked = rank_careers_fused(svec, top_k=1)
        rec = ranked[0]
        career = rec["career"]

        # 2. Matched & Gap
        matched = kg.matched_entities(career, svec)
        gap = kg.skill_gap(career, svec, n=8)

        # 3. Gap table & evidence
        gap_table = skill_gap_table(career, svec, kg, explicit_skills=True)
        evidence, _ = rag.retrieve_for_career(
            career,
            [m["name"] for m in matched if m["type"] == "tech"],
            [g["name"] for g in gap],
            top_k=5,
            backend="tfidf",
        )

        info = {
            "description": kg.occ_info[career]["description"],
            "knowledge": kg.top_knowledge(career, 4),
            "skills": kg.top_skills(career, 4),
        }
        scores = {
            "match": rec["match_score"],
            "content": rec["content_score"],
            "graph": rec["graph_score"],
            "demand": rec["india_demand"],
        }

        # 4. Generate explanation
        explanation, src = llm.generate_explanation(
            p, career, info, evidence, matched, gap, scores,
            provider=provider, api_key=api_key, gap_table=gap_table,
        )

        # 5. Build Grounding Reference Set
        ref_set = set()
        # A) From gap table
        for r in gap_table:
            sk = r.get("Skill", "").strip()
            if sk:
                ref_set.add(_norm(sk))
                ref_set.add(sk.lower())

        # B) From retrieved evidence
        for ev in evidence:
            ev_skills = str(ev.get("skills", ""))
            for tk in re.split(r"[,;]", ev_skills):
                if tk.strip():
                    ref_set.add(_norm(tk.strip()))
                    ref_set.add(tk.strip().lower())
            ev_desc = str(ev.get("description", ""))
            scanned_ev = extract_skills(ev_desc)
            for s in scanned_ev:
                ref_set.add(_norm(s))
                ref_set.add(s.lower())

        # C) From matched skills
        for m in matched:
            ref_set.add(_norm(m["name"]))
            ref_set.add(m["name"].lower())

        # 6. Extract skills from generated explanation
        explained_skills = extract_skills_from_text(explanation, kg)

        # Filter out common false-positive word overlaps
        ignore_words = {"information", "management", "systems", "development", "data", "software", "network"}
        filtered_explained = {s for s in explained_skills if s.lower() not in ignore_words}

        grounded = []
        ungrounded = []

        for sk in filtered_explained:
            norm_sk = _norm(sk)
            sk_lower = sk.lower()
            # Check direct match or alias containment
            is_supported = (
                norm_sk in ref_set
                or sk_lower in ref_set
                or any(norm_sk in r or r in norm_sk for r in ref_set if len(r) > 3)
            )
            if is_supported:
                grounded.append(sk)
            else:
                ungrounded.append(sk)

        n_total = len(filtered_explained)
        n_grounded = len(grounded)
        share = (n_grounded / n_total) if n_total > 0 else 1.0
        all_shares.append(share)

        results.append({
            "name": name,
            "career": career,
            "n_mentioned": n_total,
            "n_grounded": n_grounded,
            "share": round(share, 4),
            "grounded_skills": sorted(grounded),
            "ungrounded_skills": sorted(ungrounded),
        })

        print(
            f"{name:<16} | {career[:28]:<28} | {n_total:<9} | {n_grounded:<8} | {share:<7.1%}"
        )

    mean_share = float(sum(all_shares) / len(all_shares)) if all_shares else 0.0

    print("=" * 85)
    print(f"AVERAGE GROUNDING SHARE ACROSS 10 PROFILES: {mean_share:.2%}")
    print("=" * 85 + "\n")

    return {
        "n_profiles": len(SAMPLE_PROFILES),
        "mean_grounding_share": round(mean_share, 4),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate grounding fidelity across 10 sample profiles.")
    parser.add_argument("--provider", type=str, default="offline", help="LLM provider (offline, ollama, gemini, claude)")
    parser.add_argument("--api-key", type=str, default="", help="Optional API key")
    args = parser.parse_args()

    evaluate_grounding(provider=args.provider, api_key=args.api_key)
