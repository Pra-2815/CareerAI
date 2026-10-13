"""
selftest.py - run this BEFORE the demo:   python selftest.py
Checks every module end-to-end (no Streamlit and no internet needed) and prints PASS / FAIL.
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
results = []


def check(name, fn):
    try:
        detail = fn()
        results.append(True)
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    except Exception as e:
        results.append(False)
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)


def t_imports():
    import numpy, pandas, sklearn, pdfplumber, docx, reportlab  # noqa
    try:
        import streamlit
        return f"streamlit {streamlit.__version__}"
    except ImportError:
        raise RuntimeError("streamlit missing - run: pip install -r requirements.txt")


def t_kg():
    from kg import get_kg
    s = get_kg().stats()
    assert s["occupations"] == 24 and s["triplets"] > 5000
    return f"{s['occupations']} occupations, {s['technologies']} technologies, {s['triplets']} triplets"


def t_resolve():
    from kg import get_kg
    r = get_kg().resolve_skills(["Python", "ML", "js", "k8s", "Flutter"])
    assert "tech:Python" in r["direct"] and "tech:JavaScript" in r["direct"] and r["unmatched"] == ["Flutter"]
    assert any(k.endswith("TensorFlow") for k in r["concept"])


def t_rank():
    from kg import get_kg
    from recommender import rank_careers
    kg = get_kg()
    cases = {"Data Scientists": ["Python", "TensorFlow", "PyTorch", "scikit-learn", "pandas", "SQL"],
             "Web Developers": ["HTML", "CSS", "JavaScript", "React", "Node.js", "MongoDB"],
             "Information Security Analysts": ["Kali Linux", "Metasploit", "Wireshark", "Splunk", "Linux", "Python"],
             "Software Quality Assurance Analysts and Testers": ["Selenium", "Jira", "TestNG", "Postman", "Java", "SQL"]}
    for want, skills in cases.items():
        top = rank_careers(kg.student_vector(kg.resolve_skills(skills)), 1)[0]["career"]
        assert top == want, f"expected {want}, got {top}"
    return "4/4 profiles ranked as expected"


def t_rag():
    from rag import retrieve_for_career
    hits, idx = retrieve_for_career("Data Scientists", ["Python"], ["TensorFlow"], top_k=3)
    assert len(hits) == 3 and "Data" in hits[0]["title"]
    return idx.label


def t_resume():
    from resume_parser import extract_text, parse_resume
    for f in ("sample_resume_ml.pdf", "sample_resume_web.docx"):
        txt = extract_text(os.path.join("samples", f))
        assert not txt.startswith("ERROR"), txt
        p = parse_resume(txt)
        assert p["name"] != "Student" and len(p["skills"]) >= 8, p
    return "PDF + DOCX parsed"


def t_llm_offline():
    import llm
    from kg import get_kg
    kg = get_kg()
    vec = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    c = "Data Scientists"
    text, src = llm.generate_explanation({"name": "Test"}, c, {"description": "", "knowledge": ["Mathematics"]}, [],
                                         kg.matched_entities(c, vec), kg.skill_gap(c, vec),
                                         {"match": .5, "content": .5, "graph": .5, "demand": .9}, provider="offline")
    assert "Why this fits you" in text and "Offline" in src


def t_llm_online():
    import llm
    for prov in ("gemini", "claude"):
        key = llm.env_key(prov)
        if key:
            try:
                text, src = llm._call_gemini("Say OK", key) if prov == "gemini" else llm._call_claude("Say OK", key)
                return f"{src} reachable"
            except Exception as e:
                return f"{prov} key set but call failed ({e}) - app will use the offline explainer"
    return "no API key set - offline explainer will be used (this is fine)"


def t_skill_gap_table():
    from kg import get_kg
    from services_gap import skill_gap_table, UNKNOWN_STATUS, MISSING_STATUS
    kg = get_kg()
    career = "Data Scientists"
    # student with partial skills
    svec = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))

    # 1) resume mode (explicit_skills=False) - absent skills must NOT be "Missing"
    rows = skill_gap_table(career, svec, kg, explicit_skills=False)
    assert rows, "No rows returned"
    statuses = {r["Status"] for r in rows}
    assert MISSING_STATUS not in statuses, \
        f"explicit_skills=False must not produce '{MISSING_STATUS}'; got statuses: {statuses}"
    assert UNKNOWN_STATUS in statuses or "Possessed" in statuses, \
        f"Expected 'Unknown - needs verification' or 'Possessed' in statuses; got {statuses}"

    # 2) explicit mode - absent skills must be "Missing"
    rows_ex = skill_gap_table(career, svec, kg, explicit_skills=True)
    statuses_ex = {r["Status"] for r in rows_ex}
    assert MISSING_STATUS in statuses_ex, \
        f"explicit_skills=True must produce '{MISSING_STATUS}'; got {statuses_ex}"

    # 3) column check
    required_cols = {"Skill", "Status", "Priority", "Recommended action"}
    for row in rows:
        missing_cols = required_cols - row.keys()
        assert not missing_cols, f"Row is missing columns: {missing_cols}"

    # 4) Priority values are valid
    for row in rows:
        assert row["Priority"] in ("High", "Medium", "Low"), \
            f"Invalid priority value: {row['Priority']}"

    # 5) known-good skills are Possessed (gap items sort first; query all rows to find them)
    rows_all = skill_gap_table(career, svec, kg, explicit_skills=False, n_rows=200)
    possessed = [r for r in rows_all if r["Status"] == "Possessed"]
    assert possessed, (
        "Python + SQL student should have at least one Possessed skill for Data Scientists. "
        f"All statuses in full table: {sorted({r['Status'] for r in rows_all})}"
    )

    # 6) priorities must NOT all be the same value (rank-based variety check)
    rows_many = skill_gap_table(career, svec, kg, explicit_skills=True, n_rows=200)
    pri_vals = {r["Priority"] for r in rows_many}
    assert len(pri_vals) > 1, (
        f"Priority values are all identical: {pri_vals}. "
        "Rank-based assignment should produce High, Medium, AND Low."
    )
    assert pri_vals == {"High", "Medium", "Low"}, (
        f"Expected all three priority bands; got {pri_vals}"
    )

    # 7) near-duplicate removal: 'Amazon Elastic Compute Cloud EC2' when 'AWS' is listed
    from services_gap import _is_near_duplicate
    specific_pairs = [
        ("Amazon Elastic Compute Cloud EC2", "AWS"),
        ("Amazon Simple Storage Service S3", "AWS"),
    ]
    for a, b in specific_pairs:
        assert _is_near_duplicate(a, [b]) or _is_near_duplicate(b, [a]), (
            f"Expected near-duplicate between '{a}' and '{b}'"
        )
    # And verify distinct Amazon services are NOT considered duplicates of each other
    distinct_pairs = [
        ("Amazon DynamoDB", "AWS"),
        ("Amazon Redshift", "AWS"),
        ("MySQL", "SQL"),
        ("PostgreSQL", "SQL"),
    ]
    for a, b in distinct_pairs:
        assert not _is_near_duplicate(a, [b]), (
            f"'{a}' should NOT be a near-duplicate of '{b}'"
        )

    # 8) default n_rows is 12
    rows_default = skill_gap_table(career, svec, kg)
    assert len(rows_default) <= 12, f"Default should return <=12 rows, got {len(rows_default)}"

    # 9) Recommended action must not be identical for all rows (type-specific check)
    rows_ex12 = skill_gap_table(career, svec, kg, explicit_skills=True, n_rows=12)
    actions = [r["Recommended action"] for r in rows_ex12]
    assert len(set(actions)) > 1, "All recommended actions are identical; type-specific logic not working"

    return f"{len(rows)} rows; statuses={statuses}; priorities={pri_vals}"


def t_learning_roadmap():
    from kg import get_kg
    from services_gap import skill_gap_table, learning_roadmap
    kg = get_kg()
    career = "Data Scientists"
    svec = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    gap_rows = skill_gap_table(career, svec, kg, explicit_skills=True)

    for hpw in (5, 10, 20):
        phases = learning_roadmap(career, gap_rows, hours_per_week=hpw)
        assert len(phases) == 5, f"Expected 5 phases, got {len(phases)} for hpw={hpw}"
        required_keys = {"phase", "label", "goal", "core_skills", "project",
                         "practice_tasks", "portfolio_task", "milestone"}
        for ph in phases:
            missing = required_keys - ph.keys()
            assert not missing, f"Phase {ph['phase']} missing keys: {missing}"
            assert isinstance(ph["core_skills"], list) and ph["core_skills"], \
                f"Phase {ph['phase']} has empty core_skills"
            assert isinstance(ph["practice_tasks"], list) and len(ph["practice_tasks"]) >= 2, \
                f"Phase {ph['phase']} has too few practice_tasks"
        # Week scaling: fewer hours -> more weeks per phase
        if hpw == 5:
            assert "4" in phases[0]["label"] or "-" in phases[0]["label"], \
                f"5 h/w should yield >= 4 weeks per phase; got {phases[0]['label']}"
        if hpw == 20:
            assert phases[0]["label"] in ("Week 1", "Weeks 1-1", "Weeks 1-2"), \
                f"20 h/w should yield 1 week per phase; got {phases[0]['label']}"

    return f"5 phases validated at 3 different hours-per-week settings"


def t_pdf_report():
    from kg import get_kg
    from recommender import rank_careers
    from services_gap import skill_gap_table, learning_roadmap
    import rag, llm
    from report_pdf import build_pdf

    kg = get_kg()
    skills = ["Python", "SQL", "Git"]
    resolved = kg.resolve_skills(skills)
    svec = kg.student_vector(resolved)
    ranked_all = rank_careers(svec, top_k=None, w_demand=0.25)
    cards = []
    for rec in ranked_all[:3]:
        career = rec["career"]
        matched = kg.matched_entities(career, svec)
        gap = kg.skill_gap(career, svec, n=8)
        evidence, idx = rag.retrieve_for_career(
            career, [m["name"] for m in matched if m["type"] == "tech"],
            [g["name"] for g in gap], top_k=3, backend="tfidf",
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
        text, src = llm.generate_explanation(
            {"name": "Student", "skills": skills}, career, info, evidence,
            matched, gap, scores, provider="offline",
        )
        gt = skill_gap_table(career, svec, kg, explicit_skills=True)
        rm = learning_roadmap(career, gt, 10)
        cards.append({
            "rec": rec, "matched": matched, "gap": gap, "evidence": evidence,
            "info": info, "explanation": text, "source": src, "gap_table": gt, "roadmap": rm,
        })

    res = {
        "profile": {"name": "Test Student", "gpa": 8.5, "experience_years": 1},
        "skills": skills,
        "cards": cards,
        "all": ranked_all,
        "w_demand": 0.25,
        "hours_per_week": 10,
        "rag_label": idx.label,
        "rag_note": idx.note,
    }

    pdf_bytes = build_pdf(res)
    assert isinstance(pdf_bytes, bytes), f"Expected bytes, got {type(pdf_bytes)}"
    assert pdf_bytes.startswith(b"%PDF"), "Generated PDF does not start with %PDF header"
    assert len(pdf_bytes) > 1000, f"Generated PDF unexpectedly small: {len(pdf_bytes)} bytes"

    return f"valid PDF generated ({len(pdf_bytes):,} bytes, starts with %PDF)"


print("CareerAI self-test\n" + "-" * 40)
for n, f in [("Python packages", t_imports), ("Knowledge graph loads", t_kg), ("Skill normalisation", t_resolve),
             ("Career ranking", t_rank), ("RAG retrieval", t_rag), ("Resume parsing", t_resume),
             ("Offline explanation", t_llm_offline), ("LLM connectivity (optional)", t_llm_online),
             ("Skill-gap table", t_skill_gap_table), ("Learning roadmap", t_learning_roadmap),
             ("PDF report generation", t_pdf_report)]:
    check(n, f)
print("-" * 40)
print("ALL CHECKS PASSED - you are ready to run:  python -m streamlit run app.py" if all(results)
      else "SOME CHECKS FAILED - fix the FAIL lines above before the demo.")
sys.exit(0 if all(results) else 1)
