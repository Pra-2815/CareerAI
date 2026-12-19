"""
profile_signals.py - Additive profile signal processor & counterfactual gains for CareerAI.

Keeps original recommender.py ranking untouched; if extra profile sections
(projects, internships, certifications, proficiency, interests) are empty,
returns the original scores unchanged.
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kg import KnowledgeGraph

PROFICIENCY_WEIGHTS = {
    "Beginner": 0.60,
    "Intermediate": 0.85,
    "Advanced": 1.00,
}

INTEREST_DOMAIN_MAP = {
    "AI & Machine Learning": {
        "Machine Learning Engineers",
        "Data Scientists",
        "Computer and Information Research Scientists",
    },
    "Data Engineering & BI": {
        "Data Engineers",
        "Business Intelligence Analysts",
        "Data Warehousing Specialists",
        "Database Administrators",
        "Database Architects",
    },
    "Cloud & DevOps": {
        "DevOps Engineers",
        "Cloud Solutions Architects",
        "Computer Systems Engineers/Architects",
        "Network and Computer Systems Administrators",
    },
    "Full-Stack & Web": {
        "Full-Stack Developers",
        "Web Developers",
        "Software Developers",
        "Computer Programmers",
        "Web Administrators",
    },
    "Cybersecurity": {
        "Information Security Analysts",
        "Information Security Engineers",
        "Penetration Testers",
    },
    "Mobile & UI/UX": {
        "Mobile Application Developers",
        "UI/UX Designers",
        "Web and Digital Interface Designers",
    },
    "Blockchain & Emerging": {"Blockchain Engineers"},
    "QA & Project Mgmt": {
        "Software Quality Assurance Analysts and Testers",
        "Information Technology Project Managers",
        "Computer Systems Analysts",
    },
}

WORK_TYPE_CAREER_AFFINITY = {
    "Startup": {
        "Full-Stack Developers", "Machine Learning Engineers", "Mobile Application Developers",
        "UI/UX Designers", "DevOps Engineers", "Data Engineers",
    },
    "Product company": {
        "Software Developers", "Machine Learning Engineers", "Data Scientists",
        "Full-Stack Developers", "Cloud Solutions Architects", "DevOps Engineers",
    },
    "Service company": {
        "Software Quality Assurance Analysts and Testers", "Computer Systems Analysts",
        "Database Administrators", "Web Developers", "Information Technology Project Managers",
    },
    "Core": {
        "Computer Hardware Engineers", "Electronics Engineers, Except Computer",
        "Computer Network Architects",
    },
    "Government": {
        "Information Security Analysts", "Network and Computer Systems Administrators",
        "Computer Systems Analysts",
    },
    "Research": {
        "Computer and Information Research Scientists", "Data Scientists",
        "Machine Learning Engineers", "Computer Science Teachers, Postsecondary",
    },
}


def build_augmented_student_vector(
    base_skills: list[str],
    profile: dict,
    kg: "KnowledgeGraph",
) -> tuple[dict, list[str]]:
    """
    Build an augmented student_vector combining:
      - directly entered skills (scaled by proficiency if provided)
      - skills extracted from projects, internships, achievements (0.8 credit)
      - skills linked to selected/custom certifications (0.9 credit)

    If no extra signals exist, produces the exact same vector as
    kg.student_vector(kg.resolve_skills(base_skills)).
    """
    resolved_base = kg.resolve_skills(base_skills)
    svec = kg.student_vector(resolved_base)

    # 1. Scale top chosen skills by proficiency if set
    prof_map = profile.get("proficiency", {}) or {}
    if prof_map:
        for sk_name, level in prof_map.items():
            mult = PROFICIENCY_WEIGHTS.get(level, 1.0)
            if mult < 1.0:
                res_one = kg.resolve_skills([sk_name])
                for k in res_one["direct"]:
                    if k in svec:
                        svec[k] = round(svec[k] * mult, 4)

    # 2. Extract skills from projects, internships, achievements at 0.8 credit
    extra_tokens: list[str] = []
    for proj in profile.get("projects_list", []) or []:
        if isinstance(proj, dict):
            extra_tokens.extend(proj.get("tech_stack", []) or [])
            desc_txt = f"{proj.get('title', '')} {proj.get('description', '')} {proj.get('tech_text', '')}"
            if desc_txt.strip():
                from resume_parser import extract_skills
                extra_tokens.extend(extract_skills(desc_txt))

    for intern in profile.get("internships_list", []) or []:
        if isinstance(intern, dict):
            itxt = f"{intern.get('role', '')} {intern.get('tech_text', '')} {intern.get('summary', '')}"
            if itxt.strip():
                from resume_parser import extract_skills
                extra_tokens.extend(extract_skills(itxt))

    pref_techs = profile.get("preferred_techs", []) or []
    if pref_techs:
        res_pt = kg.resolve_skills(pref_techs)
        pt_vec = kg.student_vector(res_pt)
        for k, v in pt_vec.items():
            svec[k] = max(svec.get(k, 0.0), round(v * 0.5, 4))

    ach_txt = str(profile.get("achievements", "") or "").strip()
    if ach_txt:
        from resume_parser import extract_skills
        extra_tokens.extend(extract_skills(ach_txt))

    if extra_tokens:
        res_ext = kg.resolve_skills(extra_tokens)
        ext_vec = kg.student_vector(res_ext)
        for k, v in ext_vec.items():
            svec[k] = max(svec.get(k, 0.0), round(v * 0.8, 4))

    # 3. Map selected & custom certifications to KG entities
    cert_tokens: list[str] = []
    known_titles_to_ent: dict[str, str] = {}
    for ent, entries in getattr(kg, "courses_certs", {}).items():
        for e in entries:
            label = f"{e.get('title', '')} ({e.get('provider', '')})"
            known_titles_to_ent[label.lower()] = ent
            known_titles_to_ent[e.get("title", "").lower()] = ent

    for c_lbl in profile.get("certifications", []) or []:
        cl = str(c_lbl).strip().lower()
        if cl in known_titles_to_ent:
            cert_tokens.append(known_titles_to_ent[cl])
        else:
            from resume_parser import extract_skills
            cert_tokens.extend(extract_skills(c_lbl))

    for cc in profile.get("custom_certs", []) or []:
        cname = str(cc.get("name", "")).strip() if isinstance(cc, dict) else str(cc).strip()
        if not cname:
            continue
        from resume_parser import extract_skills
        hits = extract_skills(cname)
        if hits:
            cert_tokens.extend(hits)
        else:
            # Name similarity match against known course/cert titles
            matches = difflib.get_close_matches(cname.lower(), list(known_titles_to_ent.keys()), n=1, cutoff=0.55)
            if matches:
                cert_tokens.append(known_titles_to_ent[matches[0]])

    if cert_tokens:
        res_cert = kg.resolve_skills(cert_tokens)
        cert_vec = kg.student_vector(res_cert)
        for k, v in cert_vec.items():
            svec[k] = max(svec.get(k, 0.0), round(v * 0.9, 4))

    all_skill_names = sorted({kg.split_key(k)[1] for k in svec})
    return svec, all_skill_names


def apply_profile_signals(
    ranked_all: list[dict],
    profile: dict,
    kg: "KnowledgeGraph",
) -> list[dict]:
    """
    Apply additive profile bonuses (experience/projects readiness up to +10%,
    domain interest & work-type re-rank up to +8%, and fits_preferences flag).

    If all extra sections are empty, returns ranked_all with original scores unchanged.
    """
    interests = profile.get("interests", []) or []
    work_type = str(profile.get("work_type", "Any") or "Any")
    n_projects = len([p for p in (profile.get("projects_list", []) or []) if p.get("title")])
    intern_months = sum(
        int(i.get("months", 0) or 0)
        for i in (profile.get("internships_list", []) or [])
        if isinstance(i, dict)
    )
    exp_months = int(float(profile.get("experience_years", 0) or 0) * 12) + intern_months

    # Readiness bonus capped at +0.10
    readiness_bonus = min(0.10, (min(n_projects, 4) * 0.015) + (min(exp_months, 12) * 0.004))

    preferred_careers: set[str] = set()
    for intr in interests:
        preferred_careers.update(INTEREST_DOMAIN_MAP.get(intr, set()))
    work_careers = WORK_TYPE_CAREER_AFFINITY.get(work_type, set())

    has_any_signal = bool(preferred_careers or work_careers or readiness_bonus > 0)
    if not has_any_signal:
        for r in ranked_all:
            r.setdefault("fits_preferences", False)
        return ranked_all

    for r in ranked_all:
        car = r["career"]
        base_score = float(r.get("final_score", r["match_score"]))
        rerank_bonus = 0.0
        fits_pref = False

        if car in preferred_careers:
            rerank_bonus += 0.055
            fits_pref = True
        if car in work_careers:
            rerank_bonus += 0.025
            fits_pref = True

        rerank_bonus = min(0.08, rerank_bonus)
        new_score = round(min(1.0, base_score + rerank_bonus), 4)

        r["final_score"] = new_score
        r["match_score"] = new_score
        r["readiness"] = round(min(1.0, float(r.get("readiness", 0.0)) + readiness_bonus), 4)
        r["fits_preferences"] = fits_pref
        r["interest_match"] = car in preferred_careers

    ranked_all.sort(key=lambda x: (-x.get("final_score", x["match_score"]), x["career"]))
    for i, r in enumerate(ranked_all, start=1):
        r["rank"] = i
    return ranked_all


def counterfactual_gains(
    student_vec: dict,
    career: str,
    kg: "KnowledgeGraph",
    top_n: int = 3,
    rank_fn=None,
) -> list[dict]:
    """
    Compute top-N 'What-if' match gains: e.g. 'Learn SQL -> +6.1% match'.
    """
    if rank_fn is None:
        from recommender import rank_careers_fused
        rank_fn = rank_careers_fused

    base_recs = rank_fn(student_vec, top_k=None)
    base_score = next((r.get("final_score", r["match_score"]) for r in base_recs if r["career"] == career), 0.0)
    gaps = kg.skill_gap(career, student_vec, n=4)
    gains = []
    for g in gaps:
        ent_key = f"{g.get('type', 'tech')}:{g['name']}"
        aug_vec = dict(student_vec)
        aug_vec[ent_key] = 1.0
        new_recs = rank_fn(aug_vec, top_k=None)
        new_score = next((r.get("final_score", r["match_score"]) for r in new_recs if r["career"] == career), base_score)
        delta = round((new_score - base_score) * 100, 1)
        if delta > 0:
            gains.append({"skill": g["name"], "delta_pct": delta})
    gains.sort(key=lambda x: -x["delta_pct"])
    return gains[:top_n]
