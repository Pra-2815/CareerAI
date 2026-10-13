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
  "Possessed"                    - student already has this skill (score >= 1.0)
  "Needs improvement"            - student has partial/concept credit (0 < score < 1.0)
  "Missing"                      - student explicitly entered a skills list and it is absent
  "Unknown - needs verification" - resume-based input; skill not found in resume text
                                   (cannot confirm absence from a resume scan alone)

Priority (rank-based, not threshold-based):
  High    - top 5 by KG composite weight for this career (includes Hot/In-Demand boost)
  Medium  - ranks 6-12 by KG composite weight
  Low     - rest
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kg import KnowledgeGraph

# Thresholds for partial credit
_PARTIAL_LO = 0.01   # above this counts as "Needs improvement"
_PARTIAL_HI = 1.0    # at or above this counts as "Possessed"

# Rank-based priority bands (applied per career after sorting by composite weight)
_HIGH_BAND = 5    # top-N entities -> High
_MED_BAND  = 12   # next-N (up to rank 12 total) -> Medium; rest -> Low

# Max rows shown in UI by default
_DEFAULT_ROWS = 12

# Minimum hours-per-week scale reference
_BASE_HOURS = 10     # 10 h/w -> base plan length
_PHASE_WEEKS_BASE = 2    # base weeks per phase at _BASE_HOURS

UNKNOWN_STATUS = "Unknown - needs verification"
MISSING_STATUS = "Missing"

# ---------------------------------------------------------------------------
# Tech-type classifier (maps O*NET software category -> skill archetype)
# ---------------------------------------------------------------------------
# archetypes: language | cloud | library | database | security | tool | devops | other

_CATEGORY_ARCHETYPE = {
    "Object or component oriented development software":  "language",
    "Development environment software":                   "language",
    "Compiler and decompiler software":                   "language",
    "Interpreter software":                               "language",
    "Analytical or scientific software":                  "library",
    "Data base user interface and query software":        "database",
    "Data base management system software":               "database",
    "Object oriented data base management software":      "database",
    "Business intelligence and data analysis software":   "library",
    "Categorization or classification software":          "library",
    "Clustering software":                                "library",
    "Cloud-based data access and sharing software":       "cloud",
    "Cloud-based management software":                    "cloud",
    "Cloud-based protection or security software":        "cloud",
    "Cloud-based storage software":                       "cloud",
    "Application server software":                        "devops",
    "Configuration management software":                  "devops",
    "Operating environment software":                     "devops",
    "Communications server software":                     "devops",
    "Network monitoring software":                        "security",
    "Intrusion detection software":                       "security",
    "Authentication server software":                     "security",
    "Network security or virtual private network VPN management software": "security",
}

# Name-based heuristics for archetypes when category lookup misses
_CLOUD_KEYWORDS  = {"aws", "azure", "gcp", "cloud", "ec2", "s3", "lambda", "heroku", "vercel"}
_DB_KEYWORDS     = {"sql", "mysql", "postgres", "mongodb", "redis", "oracle", "cassandra",
                    "snowflake", "teradata", "bigquery", "database", "db"}
_DEVOPS_KEYWORDS = {"docker", "kubernetes", "jenkins", "terraform", "ansible", "k8s",
                    "ci", "cd", "git", "github", "gitlab", "linux", "bash", "shell"}
_SEC_KEYWORDS    = {"kali", "metasploit", "wireshark", "splunk", "nessus", "snort",
                    "firewall", "burp", "tcpdump", "nmap"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _tech_flags(career: str, name: str, kg: "KnowledgeGraph"):
    """Return (hot, in_demand) booleans for a tech, or (False, False) if not found."""
    flags = kg.tech.get(career, {}).get(name)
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


def _tech_archetype(name: str, kg: "KnowledgeGraph") -> str:
    """Classify a tech name into an archetype for targeted action advice."""
    cat = kg.tech_category.get(name, "")
    archetype = _CATEGORY_ARCHETYPE.get(cat)
    if archetype:
        return archetype
    # Fall back to keyword heuristics on the lowercased name
    low = name.lower()
    if any(k in low for k in _CLOUD_KEYWORDS):
        return "cloud"
    if any(k in low for k in _DB_KEYWORDS):
        return "database"
    if any(k in low for k in _DEVOPS_KEYWORDS):
        return "devops"
    if any(k in low for k in _SEC_KEYWORDS):
        return "security"
    return "tool"


def _recommended_action(status: str, name: str, entity_type: str,
                        priority: str, kg: "KnowledgeGraph" = None) -> str:
    """Skill-type-specific, actionable recommendation."""
    if status == "Possessed":
        return f"Deepen expertise — contribute to a real-world {name} project or write a technical blog post."

    if status == "Needs improvement":
        if entity_type == "tech":
            arch = _tech_archetype(name, kg) if kg else "tool"
            if arch == "language":
                return f"Build a small end-to-end project in {name} and publish it on GitHub."
            if arch == "library":
                return f"Work through the official {name} tutorial, then reproduce the results on your own dataset."
            if arch == "database":
                return f"Practise writing and optimising queries in {name}; try the free {name} sandbox or Docker image."
            if arch == "cloud":
                return f"Use the {name} free tier to deploy a mini-project; follow the official Getting Started guide."
            if arch in ("devops", "security"):
                return f"Set up a local {name} lab environment and follow a structured hands-on guide."
        return f"Review {name} concepts and apply them in at least one project submission."

    # Missing or Unknown: action depends on entity_type, archetype, and priority
    if entity_type == "tech":
        arch = _tech_archetype(name, kg) if kg else "tool"
        urgency = "this week" if priority == "High" else ("within 4 weeks" if priority == "Medium" else "when ready")
        if arch == "language":
            return f"Start a {name} beginner course ({urgency}); build and commit a small project to demonstrate it."
        if arch == "library":
            return f"Complete the {name} getting-started tutorial ({urgency}), then reproduce the examples on your own data."
        if arch == "database":
            return f"Practice {name} queries on a sample dataset ({urgency}); use the free Docker or cloud sandbox."
        if arch == "cloud":
            return f"Sign up for the {name} free tier and complete the official hands-on lab ({urgency})."
        if arch == "devops":
            return f"Follow a {name} tutorial and set it up in a personal project pipeline ({urgency})."
        if arch == "security":
            return f"Try {name} in a legal CTF/lab environment such as TryHackMe or HackTheBox ({urgency})."
        return f"Take a structured {name} course or tutorial ({urgency})."
    else:
        # skill / knowledge node
        if priority == "High":
            return f"Study and practise {name} actively — it is core to this career path."
        if priority == "Medium":
            return f"Review {name} fundamentals and apply them in project work."
        return f"Include {name} in your long-term development plan."


# ---------------------------------------------------------------------------
# Near-duplicate filter
# ---------------------------------------------------------------------------

# Vendor-alias expansions: short brand name -> extra tokens to add when computing near-dup overlap.
# This lets "AWS" subsume "Amazon Elastic Compute Cloud EC2" (both get the "amazon" token)
# while still keeping "Amazon DynamoDB" as a distinct service.
_VENDOR_ALIAS_TOKENS: dict[str, set] = {
    "aws":   {"amazon", "aws"},
    "gcp":   {"google", "cloud"},
    "azure": {"microsoft", "azure"},
}

# Long Amazon-service names that are SPECIFIC enough to keep alongside "AWS"
# (adding a service here means it will NOT be filtered as an AWS near-dup)
_AMAZON_KEEP = {
    "amazon dynamodb", "amazon redshift", "amazon sagemaker",
    "amazon web services aws sagemaker",   # distinct ML-platform entry
}


def _token_set(name: str) -> set:
    """Lowercased word tokens, dropping pure-acronym suffixes (EC2, S3, GIS, SVN…)."""
    tokens = set(name.lower().split())
    # drop 2-3-char ALL-CAPS-in-original tokens that are just ID suffixes
    cleaned = {t for t in tokens if not (len(t) <= 3 and t.isalpha())}
    # expand vendor aliases
    extras: set = set()
    for alias, expansion in _VENDOR_ALIAS_TOKENS.items():
        if alias in cleaned or alias in tokens:
            extras |= expansion
    cleaned |= extras
    return cleaned


def _is_near_duplicate(name: str, accepted: list) -> bool:
    """Return True if `name` is subsumed by any already-accepted name.

    Criteria (any):
      1. Token-set subset: one set is a proper subset of the other.
      2. Jaccard similarity of token sets >= 0.65.
      3. Vendor-prefix rule: name starts with a known long vendor prefix (e.g. 'Amazon ')
         and the short alias ('AWS') is in accepted — UNLESS the name is in _AMAZON_KEEP.
    """
    low = name.lower()

    # Vendor-prefix rule (fast path) -----------------------------------------
    if low.startswith("amazon ") and low not in _AMAZON_KEEP:
        if any(a.lower() in ("aws", "amazon web services") for a in accepted):
            return True
    if low.startswith("google cloud ") or low.startswith("google looker"):
        if any(a.lower() in ("gcp", "google cloud") for a in accepted):
            return True
    if low.startswith("microsoft ") and not low.startswith("microsoft sql"):
        if any(a.lower() in ("azure", "microsoft azure") for a in accepted):
            return True

    # Token-overlap rule -------------------------------------------------------
    toks = _token_set(name)
    for acc in accepted:
        atoks = _token_set(acc)
        if not toks or not atoks:
            continue
        if toks <= atoks or atoks <= toks:
            return True
        inter = len(toks & atoks)
        union = len(toks | atoks)
        if union > 0 and inter / union >= 0.65:
            return True
    return False



# ---------------------------------------------------------------------------
# skill_gap_table
# ---------------------------------------------------------------------------

def skill_gap_table(
    career: str,
    student_vec: dict,
    kg: "KnowledgeGraph",
    *,
    explicit_skills: bool = False,
    n_rows: int = _DEFAULT_ROWS,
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
                      When False, absence of a skill -> UNKNOWN_STATUS
                      When True,  absence of a skill -> MISSING_STATUS
    n_rows          : max rows returned (default 12)

    Returns
    -------
    list of dicts with keys:
        Skill | Type | Status | Priority | Recommended action
    """
    if career not in kg.occ_info:
        return []

    career_prof = kg.career_profile(career)   # entity_key -> weight; trivial already filtered

    # ---- Step 1: sort all entities by KG composite weight desc ----------------
    sorted_ents = sorted(career_prof.items(), key=lambda kv: -kv[1])

    # ---- Step 2: assign rank-based priority -----------------------------------
    #  Rank is determined over the full profile so the bands are consistent
    #  regardless of how many rows we ultimately show.
    rank_priority: dict[str, str] = {}
    for rank, (key, _) in enumerate(sorted_ents, start=1):
        if rank <= _HIGH_BAND:
            rank_priority[key] = "High"
        elif rank <= _MED_BAND:
            rank_priority[key] = "Medium"
        else:
            rank_priority[key] = "Low"

    # ---- Step 3: build rows (pre-dedup) --------------------------------------
    status_order = {MISSING_STATUS: 0, UNKNOWN_STATUS: 1,
                    "Needs improvement": 2, "Possessed": 3}
    priority_order = {"High": 0, "Medium": 1, "Low": 2}

    raw_rows = []
    for key, weight in sorted_ents:
        entity_type, name = kg.split_key(key)
        credit = student_vec.get(key, 0.0)

        if credit >= _PARTIAL_HI:
            status = "Possessed"
        elif credit > _PARTIAL_LO:
            status = "Needs improvement"
        elif explicit_skills:
            status = MISSING_STATUS
        else:
            status = UNKNOWN_STATUS

        pri = rank_priority[key]
        action = _recommended_action(status, name, entity_type, pri, kg)

        raw_rows.append({
            "Skill": name,
            "Type": entity_type,
            "Status": status,
            "Priority": pri,
            "Recommended action": action,
            "_weight": weight,
        })

    # ---- Step 4: sort for display (gap first, then High->Low, then weight) ---
    raw_rows.sort(key=lambda r: (
        status_order[r["Status"]],
        priority_order[r["Priority"]],
        -r["_weight"],
        r["Skill"],
    ))

    # ---- Step 5: deduplicate near-duplicates ---------------------------------
    accepted_names: list = []
    deduped: list = []
    for r in raw_rows:
        if _is_near_duplicate(r["Skill"], accepted_names):
            continue
        accepted_names.append(r["Skill"])
        deduped.append(r)

    # ---- Step 6: strip internal key and cap ----------------------------------
    for r in deduped:
        r.pop("_weight", None)

    return deduped[:n_rows]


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
