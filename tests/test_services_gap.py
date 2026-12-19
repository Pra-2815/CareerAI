"""
tests/test_services_gap.py
==========================
Pytest suite for services_gap.py:
  - Skill-gap table generation with correct column schema
  - Status assignment: 'Possessed', 'Needs improvement', 'Missing' vs 'Unknown - needs verification'
  - Priority ranking into High, Medium, Low bands
  - Learning roadmap phased generation and study-hour scaling
"""

import pytest
from kg import get_kg
from services_gap import (
    skill_gap_table,
    learning_roadmap,
    UNKNOWN_STATUS,
    MISSING_STATUS,
)


@pytest.fixture(scope="module")
def kg():
    return get_kg()


def test_skill_gap_table_schema(kg):
    """Verify that skill_gap_table returns expected columns and rows."""
    career = "Data Scientists"
    svec = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    rows = skill_gap_table(career, svec, kg, explicit_skills=False)

    assert isinstance(rows, list)
    assert len(rows) > 0

    required_cols = {"Skill", "Status", "Priority", "Recommended action"}
    for r in rows:
        assert required_cols.issubset(set(r.keys())), f"Missing keys in row: {r}"


def test_skill_gap_table_resume_mode(kg):
    """When explicit_skills=False (resume upload), absent skills must be 'Unknown - needs verification'."""
    career = "Data Scientists"
    svec = kg.student_vector(kg.resolve_skills(["Python"]))
    rows = skill_gap_table(career, svec, kg, explicit_skills=False)

    statuses = {r["Status"] for r in rows}
    assert MISSING_STATUS not in statuses, "Resume mode must never claim a skill is definitively 'Missing'"
    assert UNKNOWN_STATUS in statuses, f"Expected '{UNKNOWN_STATUS}' in resume mode statuses"


def test_skill_gap_table_explicit_mode(kg):
    """When explicit_skills=True (manual entry), absent skills must be 'Missing'."""
    career = "Data Scientists"
    svec = kg.student_vector(kg.resolve_skills(["Python"]))
    rows = skill_gap_table(career, svec, kg, explicit_skills=True)

    statuses = {r["Status"] for r in rows}
    assert MISSING_STATUS in statuses, "Explicit mode must flag absent skills as 'Missing'"
    assert UNKNOWN_STATUS not in statuses, "Explicit mode must not use 'Unknown - needs verification'"


def test_skill_gap_table_possessed(kg):
    """Verify that skills fully known by the student are marked as 'Possessed' when querying all rows."""
    career = "Software Developers"
    svec = kg.student_vector(kg.resolve_skills(["Java", "SQL", "Git", "Docker"]))
    rows = skill_gap_table(career, svec, kg, explicit_skills=True, n_rows=500)

    possessed = [r for r in rows if r["Status"] == "Possessed"]
    assert len(possessed) >= 1
    possessed_skills = {r["Skill"].lower() for r in possessed}
    assert any(k in possessed_skills for k in ["java", "sql", "git", "docker"])


def test_skill_gap_table_priority_bands(kg):
    """Verify that priorities follow rank bands: High, Medium, Low."""
    career = "Data Scientists"
    svec = kg.student_vector(kg.resolve_skills([]))
    rows = skill_gap_table(career, svec, kg, explicit_skills=True)

    priorities = [r["Priority"] for r in rows]
    assert "High" in priorities
    assert "Medium" in priorities
    # High must appear before Low
    first_high = priorities.index("High")
    first_med = priorities.index("Medium")
    assert first_high < first_med


def test_learning_roadmap_structure(kg):
    """Verify roadmap generation produces sequential phases with expected keys."""
    career = "Web Developers"
    svec = kg.student_vector(kg.resolve_skills(["HTML", "CSS"]))
    gap_rows = skill_gap_table(career, svec, kg, explicit_skills=True)

    roadmap = learning_roadmap(career, gap_rows, hours_per_week=10)
    assert isinstance(roadmap, list)
    assert len(roadmap) >= 3

    required_keys = {"phase", "label", "goal", "core_skills", "project", "practice_tasks", "portfolio_task", "milestone"}
    for p in roadmap:
        assert required_keys.issubset(set(p.keys())), f"Missing keys in roadmap phase: {p}"


def test_learning_roadmap_hours_scaling(kg):
    """Verify that lower study hours increase phase durations in week labels."""
    career = "Data Scientists"
    svec = kg.student_vector(kg.resolve_skills(["Python"]))
    gap_rows = skill_gap_table(career, svec, kg, explicit_skills=True)

    roadmap_fast = learning_roadmap(career, gap_rows, hours_per_week=20)
    roadmap_slow = learning_roadmap(career, gap_rows, hours_per_week=5)

    assert len(roadmap_fast) == len(roadmap_slow)
    # At 20 h/w -> "Week 1", "Week 2", ... (1 week per phase)
    # At 5 h/w  -> "Weeks 1-4", "Weeks 5-8", ... (4 weeks per phase)
    assert "Weeks 1-4" in roadmap_slow[0]["label"]
    assert "Week 1" in roadmap_fast[0]["label"] or "Weeks 1-1" in roadmap_fast[0]["label"]
