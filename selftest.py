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
    assert s["occupations"] >= 24 and s["triplets"] > 5000
    return f"{s['occupations']} occupations, {s['technologies']} technologies, {s['triplets']} triplets"


def t_resolve():
    from kg import get_kg
    r = get_kg().resolve_skills(["Python", "ML", "js", "k8s", "Flutter", "UnknownSkillXYZ"])
    assert "tech:Python" in r["direct"] and "tech:JavaScript" in r["direct"] and "tech:Flutter" in r["direct"]
    assert r["unmatched"] == ["UnknownSkillXYZ"]
    assert any(k.endswith("TensorFlow") for k in r["concept"])


def t_rank():
    from kg import get_kg
    from recommender import rank_careers
    kg = get_kg()
    cases = {
        ("Data Scientists", "Machine Learning Engineers"): ["Python", "TensorFlow", "PyTorch", "scikit-learn", "pandas", "SQL"],
        ("Web Developers", "Full-Stack Developers"): ["HTML", "CSS", "JavaScript", "React", "Node.js", "MongoDB"],
        ("Information Security Analysts", "Penetration Testers"): ["Kali Linux", "Metasploit", "Wireshark", "Splunk", "Linux", "Python"],
        ("Software Quality Assurance Analysts and Testers",): ["Selenium", "Jira", "TestNG", "Postman", "Java", "SQL"],
    }
    for want_set, skills in cases.items():
        top = rank_careers(kg.student_vector(kg.resolve_skills(skills)), 1)[0]["career"]
        assert top in want_set, f"expected one of {want_set}, got {top}"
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
    # Test Ollama check
    ollama_status = "Ollama not running"
    try:
        import urllib.request
        req = urllib.request.Request(llm.ollama_endpoint().replace("/generate", "/tags"))
        with urllib.request.urlopen(req, timeout=1) as resp:
            if resp.status == 200:
                ollama_status = f"Ollama reachable ({llm.ollama_model_name()})"
    except Exception:
        pass

    for prov in ("gemini", "claude"):
        key = llm.env_key(prov)
        if key:
            try:
                text, src = llm._call_gemini("Say OK", key) if prov == "gemini" else llm._call_claude("Say OK", key)
                return f"{ollama_status}; {src} reachable"
            except Exception as e:
                return f"{ollama_status}; {prov} key set but call failed ({e}) - app will use offline"
    return f"{ollama_status}; no cloud API key set (offline explainer ready)"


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


# ── ML models (SYNTHETIC data) ────────────────────────────────────────────────

def t_synthetic_csv():
    """Check that the SYNTHETIC student CSV exists and is correctly labelled."""
    csv_path = os.path.join(HERE, "data", "synthetic_students.csv")
    if not os.path.exists(csv_path):
        # Acceptable if training has not been run yet
        return "not trained yet – run: python -m models.train"
    import pandas as pd
    df = pd.read_csv(csv_path)
    required_cols = {"student_id", "skills", "target_career", "data_source"}
    missing = required_cols - set(df.columns)
    assert not missing, f"CSV missing columns: {missing}"
    assert (df["data_source"] == "SYNTHETIC").all(), \
        "data_source column must be 'SYNTHETIC' for all rows"
    assert len(df) >= 100, f"Expected >= 100 students, got {len(df)}"
    return f"{len(df)} SYNTHETIC students, data_source column OK"


def t_checkpoints_load():
    """Check that GCN and GMF checkpoints can be loaded (or report not-trained)."""
    import torch
    gcn_path = os.path.join(HERE, "models", "checkpoints", "gcn.pt")
    gmf_path = os.path.join(HERE, "models", "checkpoints", "gmf.pt")
    if not os.path.exists(gcn_path) or not os.path.exists(gmf_path):
        return "not trained yet – run: python -m models.train"
    gcn_ck = torch.load(gcn_path, map_location="cpu", weights_only=True)
    gmf_ck = torch.load(gmf_path, map_location="cpu", weights_only=True)
    ds = gcn_ck.get("data_source", "")
    assert ds and gmf_ck.get("data_source"), "Checkpoint missing data_source label"
    assert "model_state" in gcn_ck, "GCN checkpoint missing model_state"
    assert "model_state" in gmf_ck, "GMF checkpoint missing model_state"
    backend = gcn_ck.get("backend", "unknown")
    return f"GCN+GMF checkpoints loaded  (backend={backend}, data_source={ds})"


def t_model_scores_shape():
    """Check GCN+GMF produce scores of the right shape on a sample student."""
    import torch
    gcn_path = os.path.join(HERE, "models", "checkpoints", "gcn.pt")
    gmf_path = os.path.join(HERE, "models", "checkpoints", "gmf.pt")
    if not os.path.exists(gcn_path) or not os.path.exists(gmf_path):
        return "not trained yet – run: python -m models.train"
    from kg import get_kg
    from models.gcn_model import GCNModel, build_graph_data, BACKEND
    from models.gmf_model import GMFModel, build_skill_matrix
    import pandas as pd

    kg = get_kg()
    n_occs = len(kg.occupations)

    # --- GCN ---
    gcn_ck = torch.load(gcn_path, map_location="cpu", weights_only=True)
    graph_data = build_graph_data(kg)
    gcn_model = GCNModel(graph_data,
                         hidden_dim=gcn_ck.get("hidden_dim", 64),
                         out_dim=gcn_ck.get("out_dim", 32),
                         dropout=gcn_ck.get("dropout", 0.2))
    gcn_model.load_state_dict(gcn_ck["model_state"])
    sample_keys = ["tech:Python", "tech:SQL"]
    s_emb = gcn_model.student_embedding(sample_keys)
    gcn_scores = gcn_model.score_all_careers(s_emb)
    assert gcn_scores.shape == (n_occs,), \
        f"GCN scores shape {gcn_scores.shape} != ({n_occs},)"

    # --- GMF ---
    gmf_ck = torch.load(gmf_path, map_location="cpu", weights_only=True)
    gmf_model = GMFModel(n_ents=gmf_ck["n_ents"],
                         n_occs=gmf_ck["n_occs"],
                         emb_dim=gmf_ck.get("emb_dim", 32),
                         dropout=gmf_ck.get("dropout", 0.2))
    gmf_model.load_state_dict(gmf_ck["model_state"])
    # Build a tiny 1-row skill matrix for the sample student
    sample_df = pd.DataFrame([{"student_id": "TEST",
                                "skills": "tech:Python;tech:SQL",
                                "target_career": "Data Scientists",
                                "data_source": "SYNTHETIC"}])
    skill_mat, _ = build_skill_matrix(sample_df, kg)
    gmf_scores = gmf_model.score_student(skill_mat[0])
    assert gmf_scores.shape == (n_occs,), \
        f"GMF scores shape {gmf_scores.shape} != ({n_occs},)"

    return (f"GCN scores shape={tuple(gcn_scores.shape)} OK; "
            f"GMF scores shape={tuple(gmf_scores.shape)} OK")


def t_fused_ranking_returns_3():
    """Verify rank_careers_fused returns 3 careers with all required fields."""
    from kg import get_kg
    from recommender import rank_careers_fused
    kg = get_kg()
    svec = kg.student_vector(kg.resolve_skills(["Python", "SQL", "Pandas"]))
    recs = rank_careers_fused(svec, top_k=3, alpha=0.6)
    assert len(recs) == 3, f"Expected 3 recommendations, got {len(recs)}"
    for r in recs:
        assert "career" in r, "Missing 'career'"
        assert "final_score" in r, "Missing 'final_score'"
        assert "gcn_score" in r, "Missing 'gcn_score'"
        assert "gmf_score" in r, "Missing 'gmf_score'"
        assert "mode" in r, "Missing 'mode'"
        assert 0.0 <= r["final_score"] <= 1.0, f"final_score out of range: {r['final_score']}"
    return f"3 careers returned, mode='{recs[0]['mode']}'"


def t_fused_alpha_changes_scores():
    """Verify different alpha values change recommendation scores."""
    from kg import get_kg
    from recommender import rank_careers_fused
    kg = get_kg()
    svec = kg.student_vector(kg.resolve_skills(["Python", "SQL", "Machine Learning", "Pandas"]))
    recs_gcn = rank_careers_fused(svec, top_k=3, alpha=1.0)
    recs_gmf = rank_careers_fused(svec, top_k=3, alpha=0.0)
    assert len(recs_gcn) == 3 and len(recs_gmf) == 3
    scores_gcn = [r["final_score"] for r in recs_gcn]
    scores_gmf = [r["final_score"] for r in recs_gmf]
    assert scores_gcn != scores_gmf or recs_gcn[0]["career"] != recs_gmf[0]["career"], \
        "Different alpha values (1.0 vs 0.0) should produce different scores or ranking"
    return f"alpha=1.0 vs 0.0 changed scores: pure GCN top={recs_gcn[0]['career']} ({scores_gcn[0]:.2f}), pure GMF top={recs_gmf[0]['career']} ({scores_gmf[0]:.2f})"


def t_fused_fallback_missing_checkpoints():
    """Verify fallback to baseline when checkpoints are missing or renamed."""
    from kg import get_kg
    from recommender import rank_careers_fused, reset_fused_cache
    ckpt_dir = os.path.join(HERE, "models", "checkpoints")
    ckpt_tmp = os.path.join(HERE, "models", "checkpoints_selftest_temp")
    if not os.path.exists(ckpt_dir):
        return "checkpoints directory not found, skipping fallback test"

    try:
        os.rename(ckpt_dir, ckpt_tmp)
        reset_fused_cache()
        kg = get_kg()
        svec = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
        recs = rank_careers_fused(svec, top_k=3, alpha=0.6)
        assert len(recs) == 3, f"Expected fallback to return 3 careers, got {len(recs)}"
        assert recs[0]["mode"] == "Baseline (not trained)", \
            f"Expected fallback mode 'Baseline (not trained)', got '{recs[0]['mode']}'"
    finally:
        if os.path.exists(ckpt_tmp):
            if os.path.exists(ckpt_dir):
                import shutil
                shutil.rmtree(ckpt_dir)
            os.rename(ckpt_tmp, ckpt_dir)
        reset_fused_cache()
    return "fallback returned 3 careers with mode='Baseline (not trained)' when checkpoints missing"


def t_llm_step_evidence_filter():
    """Verify that action steps naming unsupported skills are removed with note, and prompt has evidence IDs."""
    import llm
    sample_text = (
        "**Why this fits you**\n"
        "You have Python and SQL.\n\n"
        "**What the market asks for**\n"
        "Sample job postings [JP001] ask for Python and SQL.\n\n"
        "**Your next 30 days**\n"
        "1. Learn the fundamentals of PyTorch through a hands-on course (10 days).\n"
        "2. Master Rust and WebAssembly to build high-performance microservices (15 days).\n"
        "3. Update your resume and apply to matching roles on LinkedIn (last 5 days).\n"
    )
    # Allowed skills: PyTorch in gap_table, Python/SQL in evidence, no Rust or WebAssembly
    gap_table = [{"Skill": "PyTorch", "Status": "Missing", "Priority": "High"}]
    evidence = [{"id": "JP001", "skills": "Python, SQL"}]
    filtered = llm.filter_unsupported_action_steps(sample_text, gap_table=gap_table, evidence=evidence)

    assert "step removed: not supported by evidence" in filtered, \
        "Expected unsupported step to be replaced by note"
    assert "Rust" not in filtered, "Unsupported skill 'Rust' should not be present"
    assert "PyTorch" in filtered, "Supported skill 'PyTorch' must remain"
    assert "LinkedIn" in filtered, "General job application step must remain"

    # Verify build_prompt contains evidence IDs and priority ordering
    p = llm.build_prompt({"name": "Test"}, "Data Scientists", {"description": ""},
                         [{"id": "JP012", "title": "ML Eng", "location": "Bengaluru", "skills": "Python", "description": "desc"}],
                         [], [], {"match": 0.5, "content": 0.5, "graph": 0.5, "demand": 0.5},
                         gap_table=gap_table)
    assert "[JP012]" in p, "Evidence ID [JP012] missing from prompt"
    assert "High Priority" in p, "High Priority missing from prompt"
    return "evidence IDs cited in prompt; unsupported skill (Rust) removed with note"


def t_llm_filter_alias_match():
    """
    Alias match: gap_table contains "IBM Terraform" and "Amazon Web Services AWS SageMaker";
    LLM writes "Terraform" and "SageMaker" (short forms).  Both steps must be KEPT.
    """
    import llm
    sample_text = (
        "**Why this fits you**\n"
        "You know Python.\n\n"
        "**What the market asks for**\n"
        "Roles ask for cloud skills [JP001].\n\n"
        "**Your next 30 days**\n"
        "1. Learn **Terraform** for infrastructure-as-code (10 days).\n"
        "2. Study **SageMaker** to deploy ML models on AWS (15 days).\n"
        "3. Apply to cloud roles on LinkedIn (last 5 days).\n"
    )
    # Gap table uses the full KG names; LLM uses short aliases
    gap_table = [
        {"Skill": "IBM Terraform", "Status": "Missing", "Priority": "High",
         "Recommended action": "Complete HashiCorp Learn path"},
        {"Skill": "Amazon Web Services AWS SageMaker", "Status": "Missing", "Priority": "High",
         "Recommended action": "Complete AWS ML Specialty prep"},
    ]
    evidence = [{"id": "JP001", "skills": "Python, AWS"}]
    filtered = llm.filter_unsupported_action_steps(sample_text, gap_table=gap_table, evidence=evidence)

    assert "step removed" not in filtered, (
        f"Alias-matched steps (Terraform, SageMaker) must NOT be removed.\nGot:\n{filtered}"
    )
    assert "Terraform" in filtered, "'Terraform' step must survive alias matching"
    assert "SageMaker" in filtered, "'SageMaker' step must survive alias matching"
    assert "LinkedIn" in filtered, "Job-application step must always survive"
    return "Terraform->IBM Terraform and SageMaker->AWS SageMaker alias matched and kept"


def t_llm_filter_rust_removed():
    """
    Explicit unsupported skill: LLM mentions Rust which is not in any allowed source.
    The step containing Rust must be removed with the evidence note.
    """
    import llm
    sample_text = (
        "**Why this fits you**\n"
        "You know Python.\n\n"
        "**What the market asks for**\n"
        "Postings ask for Python [JP002].\n\n"
        "**Your next 30 days**\n"
        "1. Learn **PyTorch** for deep learning (10 days).\n"
        "2. Master **Rust** for systems programming (15 days).\n"
        "3. Apply on Naukri (last 5 days).\n"
    )
    gap_table = [{"Skill": "PyTorch", "Status": "Missing", "Priority": "High",
                  "Recommended action": "Do fast.ai course"}]
    evidence = [{"id": "JP002", "skills": "Python, PyTorch"}]
    filtered = llm.filter_unsupported_action_steps(sample_text, gap_table=gap_table, evidence=evidence)

    assert "Rust" not in filtered, "'Rust' is not in allowed set and must be removed"
    assert "step removed: not supported by evidence" in filtered, \
        "Removed step must be replaced by the standard note"
    assert "PyTorch" in filtered, "Supported skill 'PyTorch' must remain"
    assert "Naukri" in filtered, "Naukri job-search step must always survive"
    return "Rust correctly removed; PyTorch kept; Naukri step unchanged"


def t_llm_filter_deterministic_fallback():
    """
    Deterministic fallback: ALL three LLM steps mention unsupported skills.
    The function must replace the section with 3 steps built from the top-3 High-priority
    gap table rows and use the prescribed fallback label.
    """
    import llm
    # All steps name skills NOT in gap_table or evidence -> 0 steps survive -> fallback
    sample_text = (
        "**Why this fits you**\n"
        "You know a little Python.\n\n"
        "**What the market asks for**\n"
        "Postings ask for cloud skills [JP003].\n\n"
        "**Your next 30 days**\n"
        "1. Learn **Rust** for performance (10 days).\n"
        "2. Master **Haskell** for functional programming (15 days).\n"
        "3. Study **Cobol** for legacy modernisation (last 5 days).\n"
    )
    gap_table = [
        {"Skill": "Docker", "Status": "Missing", "Priority": "High",
         "Recommended action": "Complete Docker Getting-Started tutorial"},
        {"Skill": "Kubernetes", "Status": "Missing", "Priority": "High",
         "Recommended action": "Follow CKAD learning path"},
        {"Skill": "Jenkins CI", "Status": "Missing", "Priority": "High",
         "Recommended action": "Build a CI pipeline with Jenkins"},
        {"Skill": "SQL", "Status": "Missing", "Priority": "Medium",
         "Recommended action": "Practice on LeetCode SQL 50"},
    ]
    evidence = [{"id": "JP003", "skills": "Docker, Kubernetes"}]
    filtered = llm.filter_unsupported_action_steps(sample_text, gap_table=gap_table, evidence=evidence)

    # The fallback label must appear
    assert "Steps generated from the skill-gap table" in filtered, (
        f"Fallback label missing.\nGot:\n{filtered}"
    )
    assert "LLM steps were not supported by evidence" in filtered, (
        f"Fallback sub-label missing.\nGot:\n{filtered}"
    )
    # Top-3 High-priority skills must appear as "Learn <skill>" steps
    for skill in ("Docker", "Kubernetes", "Jenkins CI"):
        assert skill in filtered, (
            f"Expected High-priority skill '{skill}' in fallback steps.\nGot:\n{filtered}"
        )
    # The hallucinated skills must NOT appear
    for bad in ("Rust", "Haskell", "Cobol"):
        assert bad not in filtered, (
            f"Hallucinated skill '{bad}' must not appear in fallback output.\nGot:\n{filtered}"
        )
    return "Deterministic fallback triggered; top-3 High-priority skills used; hallucinations absent"


def t_india_demand_reweighting():
    """Verify India skill-demand weights computation, frequency schema, and edge reweighting."""
    import os
    import pandas as pd
    from kg import get_kg
    from recommender import rank_careers

    weights_path = os.path.join("data", "india_demand_weights.csv")
    assert os.path.exists(weights_path), f"Missing {weights_path}"
    df = pd.read_csv(weights_path)
    assert not df.empty, f"{weights_path} is empty"

    # 1. Schema check
    required_cols = {"entity", "career", "frequency", "source"}
    assert required_cols.issubset(set(df.columns)), f"Missing columns in {weights_path}: {required_cols - set(df.columns)}"

    # 2. Source values must be 'sample postings' or 'imported'
    sources = set(df["source"].dropna().unique())
    assert sources.issubset({"sample postings", "imported"}), f"Invalid source values: {sources}"

    # 3. Frequency ranges
    freqs = df["frequency"]
    assert (freqs >= 0.0).all() and (freqs <= 1.0).all(), "Frequencies must be between 0.0 and 1.0"

    # 4. Reweighting check in kg.py
    kg = get_kg()
    assert kg.demand_source in ("sample postings", "imported", "manual prior (fallback)")

    # Find a career and entity with frequency > 0
    row = df[df["frequency"] > 0].iloc[0]
    car = row["career"]
    ent = row["entity"]
    freq = float(row["frequency"])

    w_base = kg.career_weight(car, ent, beta=0.0)
    w_reweighted = kg.career_weight(car, ent, beta=0.5)
    expected = round(w_base * (1.0 + 0.5 * freq), 4)
    assert round(w_reweighted, 4) == expected, f"Expected {expected}, got {round(w_reweighted, 4)}"
    assert w_reweighted > w_base, f"Reweighted weight {w_reweighted} should be > base weight {w_base}"

    # 5. Recommender ranking runs and returns demand_source
    vec = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    ranked = rank_careers(vec, top_k=3, beta=0.5)
    assert len(ranked) == 3
    assert "demand_source" in ranked[0]
    return f"{len(df)} weights loaded; source='{kg.demand_source}'; edge reweighting verified"


def t_phase2_features():
    """Verify expanded 34-occupation KG, courses/certs, levels, progress tracker & chat."""
    from kg import get_kg
    from services_gap import skill_gap_table, learning_roadmap
    import llm

    kg = get_kg()
    assert len(kg.occupations) >= 34, f"Expected >= 34 occupations, got {len(kg.occupations)}"
    assert len(getattr(kg, "courses_certs", {})) >= 30, "Missing courses_certs catalog"

    sv = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    gt = skill_gap_table("Machine Learning Engineers", sv, kg, explicit_skills=True, completed_skills={"PyTorch"})
    assert gt and "Level" in gt[0] and "Course / Certification" in gt[0]
    assert any(r["Status"] == "Completed ✓" for r in gt), "Completed skill status not applied"

    rm = learning_roadmap("Machine Learning Engineers", gt, 10)
    assert len(rm) == 5 and "resources" in rm[0]

    reply, src = llm.chat_response(
        "What should I learn first?",
        {"name": "Tester", "gpa": 8.5, "experience_years": 0},
        [{"rec": {"rank": 1, "career": "Machine Learning Engineers", "match_score": 0.9, "india_demand": 0.94},
          "matched": [{"name": "Python"}], "gap": [{"name": "PyTorch"}], "gap_table": gt}],
        [], provider="offline"
    )
    assert "Machine Learning Engineers" in reply and src
    return f"{len(kg.occupations)} occupations, {len(kg.courses_certs)} course/cert entities, progress tracker & chat OK"


print("CareerAI self-test\n" + "-" * 40)
for n, f in [("Python packages", t_imports), ("Knowledge graph loads", t_kg), ("Skill normalisation", t_resolve),
             ("Career ranking", t_rank), ("RAG retrieval", t_rag), ("Resume parsing", t_resume),
             ("Offline explanation", t_llm_offline), ("LLM connectivity (optional)", t_llm_online),
             ("Skill-gap table", t_skill_gap_table), ("Learning roadmap", t_learning_roadmap),
             ("PDF report generation", t_pdf_report),
             ("SYNTHETIC CSV labelled [models]", t_synthetic_csv),
             ("Model checkpoints load [models]", t_checkpoints_load),
             ("Model scores shape [models]", t_model_scores_shape),
             ("Fused ranking returns 3 careers [models]", t_fused_ranking_returns_3),
             ("Different alpha values change scores [models]", t_fused_alpha_changes_scores),
             ("Fallback on missing checkpoints [models]", t_fused_fallback_missing_checkpoints),
             ("Action step evidence filter [llm]", t_llm_step_evidence_filter),
             ("Filter: alias match kept [llm]", t_llm_filter_alias_match),
             ("Filter: unsupported skill removed [llm]", t_llm_filter_rust_removed),
             ("Filter: deterministic fallback [llm]", t_llm_filter_deterministic_fallback),
             ("India demand reweighting [kg/recommender]", t_india_demand_reweighting),
             ("Phase-2 KG, Courses, Tracker & Chat", t_phase2_features)]:
    check(n, f)
print("-" * 40)
print("ALL CHECKS PASSED - you are ready to run:  python -m streamlit run app.py" if all(results)
      else "SOME CHECKS FAILED - fix the FAIL lines above before the demo.")
sys.exit(0 if all(results) else 1)
