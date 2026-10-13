"""
services_gap.py - Skill-gap table and learning roadmap for CareerAI.

Public API:
  skill_gap_table(career, student_vec, kg) -> list[dict]
      Returns one row per relevant skill/tech with columns:
        Skill | Status | Priority | Recommended action

  learning_roadmap(career, gap_rows, hours_per_week) -> list[dict]
      Returns weekly-phase dicts, each with:
        phase | weeks | goal | core_skills | project |
        practice_tasks | portfolio_task | milestone

Status vocabulary:
  "Possessed"                 - student already has this skill (score >= 1.0)
  "Needs improvement"         - student has partial/concept credit (0 < score < 1.0)
  "Missing"                   - student explicitly entered a skills list and it is absent
  "Unknown - needs verification" - resume-based input and skill is not mentioned
                                   (we cannot confirm absence from resume text alone)

Priority:
  High    - In-Demand OR Hot flag in O*NET, or O*NET importance >= 4.0
  Medium  - In-Demand/Hot not set, importance 2.5-3.9
  Low     - importance < 2.5 and no market flags
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kg import KnowledgeGraph

# Thresholds for partial credit
_PARTIAL_LO = 0.01   # above this counts as "Needs improvement"
_PARTIAL_HI = 1.0    # at or above this counts as "Possessed"

# O*NET importance thresholds for priority assignment
_PRIORITY_HIGH_IMP = 4.0
_PRIORITY_MED_LO = 2.5

# Minimum hours-per-week scale reference
_BASE_HOURS = 10     # 10 h/w -> base plan length
_PHASE_WEEKS_BASE = 2    # base weeks per phase at _BASE_HOURS

UNKNOWN_STATUS = "Unknown - needs verification"
MISSING_STATUS = "Missing"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _tech_flags(career: str, name: str, kg: "KnowledgeGraph"):
    """Return (hot, in_demand) booleans for a tech, or (False, False) if not found."""
    tech_dict = kg.tech.get(career, {})
    flags = tech_dict.get(name)
    if flags is None:
        return False, False
    return bool(flags[0]), bool(flags[1])


def _skill_importance(career: str, name: str, kg: "KnowledgeGraph") -> float:
    """Return O*NET importance weight (1-5) for a skill or knowledge node, 0 if absent."""
    v = kg.skills.get(career, {}).get(name)
    if v is not None:
        return float(v)
    v = kg.knowledge.get(career, {}).get(name)
    if v is not None:
        return float(v)
    return 0.0


def _priority(career: str, entity_type: str, name: str, kg: "KnowledgeGraph") -> str:
    """Assign High/Medium/Low priority from market flags and O*NET importance."""
    if entity_type == "tech":
        hot, ind = _tech_flags(career, name, kg)
        if hot or ind:
            return "High"
        key = f"tech:{name}"
        idf = kg.idf.get(key, 1.0)
        if idf >= 1.5:
            return "Medium"
        return "Low"
    else:
        imp = _skill_importance(career, name, kg)
        if imp >= _PRIORITY_HIGH_IMP:
            return "High"
        if imp >= _PRIORITY_MED_LO:
            return "Medium"
        return "Low"


def _recommended_action(status: str, name: str, entity_type: str, priority: str) -> str:
    """Short, actionable suggestion based on status + type."""
    if status == "Possessed":
        return f"Deepen expertise - work on advanced {name} projects for your portfolio."
    if status == "Needs improvement":
        if entity_type == "tech":
            return f"Practise {name} through hands-on mini-projects; aim for at least one portfolio item."
        return f"Review {name} concepts; apply them in your project work."
    if status == MISSING_STATUS:
        if priority == "High":
            return f"High priority - start a structured {name} course this week."
        if priority == "Medium":
            return f"Take an introductory {name} course within the next month."
        return "Add to your long-term learning queue."
    # Unknown - needs verification
    if priority == "High":
        return f"Verify whether you have {name} experience; if not, begin a structured course soon."
    return f"Self-assess your {name} proficiency; add it explicitly to your skills if you have it."


# ---------------------------------------------------------------------------
# skill_gap_table
# ---------------------------------------------------------------------------

def skill_gap_table(
    career: str,
    student_vec: dict,
    kg: "KnowledgeGraph",
    *,
    explicit_skills: bool = False,
    n_rows: int = 20,
) -> list:
    """
    Build the skill-gap table for one career.

    Parameters
    ----------
    career          : occupation title (must be in kg.occupations)
    student_vec     : {entity_key: credit} from kg.student_vector(kg.resolve_skills(...))
    kg              : KnowledgeGraph instance
    explicit_skills : True  -> student supplied an explicit skills list (multiselect / manual)
                      False -> input came from resume text scanning (default)
                      When False, absence of a skill -> "Unknown - needs verification"
                      When True,  absence of a skill -> "Missing"
    n_rows          : max number of rows returned (sorted by priority then name)

    Returns
    -------
    list of dicts, each with keys:
        Skill | Type | Status | Priority | Recommended action
    """
    if career not in kg.occ_info:
        return []

    career_prof = kg.career_profile(career)   # entity_key -> weight; trivial already filtered

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    status_order = {MISSING_STATUS: 0, UNKNOWN_STATUS: 1,
                    "Needs improvement": 2, "Possessed": 3}

    rows = []
    for key, weight in career_prof.items():
        entity_type, name = kg.split_key(key)
        credit = student_vec.get(key, 0.0)

        # determine Status
        if credit >= _PARTIAL_HI:
            status = "Possessed"
        elif credit > _PARTIAL_LO:
            status = "Needs improvement"
        elif explicit_skills:
            status = MISSING_STATUS
        else:
            status = UNKNOWN_STATUS

        pri = _priority(career, entity_type, name, kg)
        action = _recommended_action(status, name, entity_type, pri)

        rows.append({
            "Skill": name,
            "Type": entity_type,
            "Status": status,
            "Priority": pri,
            "Recommended action": action,
            "_weight": weight,
        })

    # Sort: non-Possessed first, then by priority, then by weight desc
    rows.sort(key=lambda r: (
        status_order[r["Status"]],
        priority_order[r["Priority"]],
        -r["_weight"],
        r["Skill"],
    ))

    for r in rows:
        r.pop("_weight", None)

    return rows[:n_rows]


# ---------------------------------------------------------------------------
# learning_roadmap
# ---------------------------------------------------------------------------

_PHASE_TEMPLATES = [
    {
        "goal": "Foundation - set up environment, understand core concepts",
        "project": "Hello-world pipeline using {skills_str}",
        "practice": [
            "Complete official tutorial / getting-started guide",
            "Build 3 small exercises from docs or a MOOC",
            "Read the first two chapters of a recommended book",
        ],
        "portfolio_task": "Publish a 'getting started' repo on GitHub with a clear README",
        "milestone": "Can write and run basic programs / scripts using {skills_str}",
    },
    {
        "goal": "Core skills - build practical proficiency",
        "project": "Mini-project: end-to-end {career_short} task with {skills_str}",
        "practice": [
            "Complete a MOOC module with graded assignments",
            "Solve 10 practice problems (LeetCode / Kaggle / HackerRank)",
            "Write a short blog post or Jupyter notebook explaining what you learned",
        ],
        "portfolio_task": "Add the mini-project to GitHub with documentation and results",
        "milestone": "Can complete a {career_short}-style task independently using {skills_str}",
    },
    {
        "goal": "Integration - combine skills in a realistic scenario",
        "project": "Integrated {career_short} project combining all phase skills",
        "practice": [
            "Contribute to an open-source repo or a team project",
            "Review 3 peer GitHub projects and open constructive issues",
            "Set up CI/CD or automated tests for your project",
        ],
        "portfolio_task": "Deploy or demo the project; record a 2-min walkthrough video",
        "milestone": "Can explain design choices and trade-offs in a technical interview setting",
    },
    {
        "goal": "Advanced topics - depth, optimisation, production readiness",
        "project": "Performance-tuned or production-ready version of the integration project",
        "practice": [
            "Read 2 research papers or advanced tutorials",
            "Optimise and benchmark your solution",
            "Present findings in a team meeting or study group",
        ],
        "portfolio_task": "Write a technical case study (Medium / LinkedIn article or README update)",
        "milestone": "Portfolio demonstrates depth; ready for technical screening for {career_short} roles",
    },
    {
        "goal": "Capstone & job preparation",
        "project": "Capstone: original {career_short} project using full skill stack",
        "practice": [
            "Mock interviews (technical + behavioural)",
            "Tailor your resume and LinkedIn profile",
            "Apply to at least 3 {career_short} job listings and track responses",
        ],
        "portfolio_task": "Pin capstone project on GitHub; write a LinkedIn post about your journey",
        "milestone": "Ready to apply for junior / fresher {career_short} positions confidently",
    },
]


def _phase_weeks(hours_per_week: int) -> int:
    """How many weeks each phase lasts, scaled to available time."""
    raw = _PHASE_WEEKS_BASE * (_BASE_HOURS / max(hours_per_week, 1))
    return max(1, round(raw))


def learning_roadmap(
    career: str,
    gap_rows: list,
    hours_per_week: int = 10,
) -> list:
    """
    Build a weekly-phased learning roadmap.

    Parameters
    ----------
    career          : career title string (used for labels)
    gap_rows        : output of skill_gap_table() - used to assign skills to phases
    hours_per_week  : student's available study time (from sidebar slider)

    Returns
    -------
    list of phase dicts, each with:
        phase         int
        label         "Weeks X-Y"
        goal          str
        core_skills   list[str]
        project       str
        practice_tasks list[str]
        portfolio_task str
        milestone     str
    """
    high   = [r["Skill"] for r in gap_rows if r["Priority"] == "High"   and r["Status"] != "Possessed"]
    medium = [r["Skill"] for r in gap_rows if r["Priority"] == "Medium" and r["Status"] != "Possessed"]
    low    = [r["Skill"] for r in gap_rows if r["Priority"] == "Low"    and r["Status"] != "Possessed"]
    have   = [r["Skill"] for r in gap_rows if r["Status"] == "Possessed"]

    phase_skills = [
        (high[:3] or medium[:2] or ["core tools for " + career])[:4],
        ((high[3:] or []) + (medium[:3] or []))[:4] or medium[:4] or ["intermediate topics"],
        (medium[3:] + low[:3])[:4] or low[:4] or ["integration topics"],
        (low[3:])[:4] or (medium[-2:] if medium else []) or ["advanced topics"],
        (have[:3] or high[:2] or medium[:2] or ["full skill stack"])[:4],
    ]

    for i, bucket in enumerate(phase_skills):
        if not bucket:
            phase_skills[i] = [f"{career} core skills (phase {i + 1})"]

    pw = _phase_weeks(hours_per_week)
    # Trim career name for readability
    career_short = " ".join(career.rstrip("s").split(" and ")[0].strip().split()[:3])

    phases = []
    week_start = 1

    for idx, tmpl in enumerate(_PHASE_TEMPLATES):
        skills_here = phase_skills[idx] if idx < len(phase_skills) else phase_skills[-1]
        skills_str = ", ".join(skills_here)

        def fmt(s: str, _ss: str = skills_str, _cs: str = career_short) -> str:
            return s.format(skills_str=_ss, career_short=_cs)

        week_end = week_start + pw - 1
        label = f"Weeks {week_start}-{week_end}" if pw > 1 else f"Week {week_start}"

        phases.append({
            "phase": idx + 1,
            "label": label,
            "goal": tmpl["goal"],
            "core_skills": skills_here,
            "project": fmt(tmpl["project"]),
            "practice_tasks": [fmt(t) for t in tmpl["practice"]],
            "portfolio_task": fmt(tmpl["portfolio_task"]),
            "milestone": fmt(tmpl["milestone"]),
        })
        week_start = week_end + 1

    return phases
