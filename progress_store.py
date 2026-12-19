"""
progress_store.py - Persistent JSON storage for CareerAI skill completion progress.

Stores per-student, per-career completed skills in `progress.json` at project root.
Handles missing or corrupted files safely and prevents duplicate skill entries.
"""

from __future__ import annotations

import datetime
import json
import os
import re

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROGRESS_FILE = os.path.join(ROOT_DIR, "progress.json")


def make_profile_id(profile: dict | None) -> str:
    """Build a deterministic, collision-resistant identifier for a student profile."""
    if not profile:
        return "student_default"
    name = str(profile.get("name", "Student") or "Student").strip().lower()
    deg = str(profile.get("degree", "") or "").strip().lower()
    branch = str(profile.get("branch", "") or "").strip().lower()
    grad = str(profile.get("grad_year", "") or profile.get("year", "") or "").strip().lower()
    raw = "_".join(p for p in (name, deg, branch, grad) if p)
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug or "student_default"


def _empty_store() -> dict:
    return {"version": 1, "profiles": {}}


def load_progress(path: str = PROGRESS_FILE) -> dict:
    """Load progress.json safely; create it if missing or reset safely if corrupted."""
    if not os.path.exists(path):
        save_progress(_empty_store(), path=path)
        return _empty_store()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or "profiles" not in data or not isinstance(data["profiles"], dict):
            return _empty_store()
        return data
    except Exception:
        return _empty_store()


def save_progress(data: dict, path: str = PROGRESS_FILE) -> None:
    """Persist progress dict atomically to progress.json."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def get_completed_skills(
    profile_id: str,
    career: str | None = None,
    path: str = PROGRESS_FILE,
) -> list[str]:
    """
    Return deduplicated completed skill names for `profile_id`.
    If `career` is provided, returns skills completed for that career;
    otherwise returns the union across all careers for that profile.
    """
    data = load_progress(path=path)
    p_entry = data.get("profiles", {}).get(profile_id, {})
    if not p_entry:
        return []
    if career:
        c_entry = p_entry.get("careers", {}).get(career, {})
        skills = c_entry.get("completed_skills", [])
    else:
        skills = list(p_entry.get("all_completed_skills", []))
        for c_entry in p_entry.get("careers", {}).values():
            skills.extend(c_entry.get("completed_skills", []))
    return list(dict.fromkeys(str(s).strip() for s in skills if str(s).strip()))


def set_skill_completed(
    profile_id: str,
    career: str,
    skill: str,
    completed: bool,
    path: str = PROGRESS_FILE,
) -> list[str]:
    """
    Mark `skill` completed or uncompleted for `(profile_id, career)` and save to progress.json.
    Returns the updated deduplicated list of all completed skills for `profile_id`.
    """
    skill_clean = str(skill).strip()
    if not skill_clean:
        return get_completed_skills(profile_id, path=path)

    data = load_progress(path=path)
    profiles = data.setdefault("profiles", {})
    p_entry = profiles.setdefault(
        profile_id,
        {"profile_id": profile_id, "careers": {}, "all_completed_skills": []},
    )
    careers = p_entry.setdefault("careers", {})
    c_entry = careers.setdefault(
        career,
        {"completed_skills": [], "status": "in_progress", "updated_at": ""},
    )

    existing = list(dict.fromkeys(str(s).strip() for s in c_entry.get("completed_skills", []) if str(s).strip()))
    lower_map = {s.lower(): s for s in existing}

    if completed:
        if skill_clean.lower() not in lower_map:
            existing.append(skill_clean)
    else:
        existing = [s for s in existing if s.lower() != skill_clean.lower()]

    c_entry["completed_skills"] = existing
    c_entry["status"] = "completed" if existing else "not_started"
    c_entry["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")

    # Recompute profile-wide deduplicated union
    union_skills: list[str] = []
    seen_low: set[str] = set()
    for ce in careers.values():
        for sk in ce.get("completed_skills", []):
            low = sk.lower()
            if low not in seen_low:
                seen_low.add(low)
                union_skills.append(sk)
    p_entry["all_completed_skills"] = union_skills

    save_progress(data, path=path)
    return union_skills
