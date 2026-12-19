"""
tests/test_ps2_e2e.py - End-to-end verification of PS-2 enhancements.
"""

import os
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth_store import authenticate_user, register_user
from kg import get_kg
from profile_signals import apply_profile_signals, build_augmented_student_vector, counterfactual_gains
from progress_store import get_completed_skills, load_progress, make_profile_id, set_skill_completed
from recommender import rank_careers_fused
from resume_parser import is_valid_resume
from services_gap import learning_roadmap, rich_gap_details, skill_gap_table


def test_progress_store_persistence_and_isolation():
    with tempfile.TemporaryDirectory() as td:
        pfile = os.path.join(td, "progress.json")
        p1 = make_profile_id({"name": "Alice", "degree": "B.Tech", "branch": "IT"})
        p2 = make_profile_id({"name": "Bob", "degree": "B.Tech", "branch": "CSE"})

        # Missing file auto-creates
        data = load_progress(path=pfile)
        assert os.path.exists(pfile)
        assert data["profiles"] == {}

        # Save & deduplicate
        set_skill_completed(p1, "Data Scientists", "PyTorch", True, path=pfile)
        set_skill_completed(p1, "Data Scientists", "PyTorch", True, path=pfile)
        assert get_completed_skills(p1, "Data Scientists", path=pfile) == ["PyTorch"]
        assert get_completed_skills(p2, "Data Scientists", path=pfile) == []

        # Untick
        set_skill_completed(p1, "Data Scientists", "PyTorch", False, path=pfile)
        assert get_completed_skills(p1, "Data Scientists", path=pfile) == []

        # Corrupted file safe handling
        with open(pfile, "w", encoding="utf-8") as fh:
            fh.write("{bad json")
        assert load_progress(path=pfile)["profiles"] == {}


def test_rich_gap_levels_and_high_demand_toggle():
    kg = get_kg()
    sv = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    res = rich_gap_details("Machine Learning Engineers", sv, kg, explicit_skills=True, prioritize_high_demand=True)
    grouped = res["grouped"]
    assert set(grouped.keys()) == {"Beginner", "Intermediate", "Advanced"}
    total = sum(len(v) for v in grouped.values())
    assert total > 0
    for lvl_items in grouped.values():
        for item in lvl_items:
            assert "provider" in item and "duration" in item and "free_or_paid" in item


def test_roadmap_hours_scaling_and_completed_skills():
    kg = get_kg()
    sv = kg.student_vector(kg.resolve_skills(["Python", "SQL"]))
    gt = skill_gap_table("Data Scientists", sv, kg, explicit_skills=True, completed_skills={"Docker"})
    rm_10 = learning_roadmap("Data Scientists", gt, hours_per_week=10)
    rm_25 = learning_roadmap("Data Scientists", gt, hours_per_week=25)
    assert sum(p["weeks"] for p in rm_10) > sum(p["weeks"] for p in rm_25)


def test_profile_signals_additive_and_noop_when_empty():
    kg = get_kg()
    base_skills = ["Python", "SQL", "Git"]
    empty_prof = {"name": "Student", "interests": [], "work_type": "Any", "projects_list": [], "internships_list": []}
    svec_empty, _ = build_augmented_student_vector(base_skills, empty_prof, kg)
    recs_base = rank_careers_fused(svec_empty, top_k=None, alpha=0.45)
    recs_after_empty = apply_profile_signals([dict(r) for r in recs_base], empty_prof, kg)
    assert [r["career"] for r in recs_base[:3]] == [r["career"] for r in recs_after_empty[:3]]

    rich_prof = {
        "name": "Aarav",
        "interests": ["Cloud & DevOps"],
        "work_type": "Startup",
        "projects_list": [{"title": "K8s CI/CD", "description": "Deployed Docker on Kubernetes with Terraform", "tech_stack": ["Docker", "Kubernetes"], "tech_text": "AWS"}],
        "internships_list": [{"company": "CloudCo", "role": "DevOps Intern", "months": 3, "tech_text": "Linux, Jenkins CI", "summary": "Automated pipelines"}],
    }
    svec_rich, _ = build_augmented_student_vector(base_skills, rich_prof, kg)
    assert len(svec_rich) > len(svec_empty)
    gains = counterfactual_gains(svec_empty, "Data Scientists", kg, top_n=3)
    assert isinstance(gains, list)


def test_auth_store_and_user_isolation():
    with tempfile.TemporaryDirectory() as td:
        ufile = os.path.join(td, "users.json")
        ok, msg = register_user("pranuthi_it", "pass1234", "Pranuthi", path=ufile)
        assert ok, msg
        ok_dup, _ = register_user("pranuthi_it", "pass1234", "Pranuthi", path=ufile)
        assert not ok_dup
        ok_auth, u_obj, _ = authenticate_user("pranuthi_it", "pass1234", path=ufile)
        assert ok_auth and u_obj["username"] == "pranuthi_it"
        ok_bad, _, _ = authenticate_user("pranuthi_it", "wrong", path=ufile)
        assert not ok_bad


def test_theory_pdf_rejection_and_resume_acceptance():
    theory_txt = (
        "UNIT-I: Introduction to Operating Systems. Course Objectives: Understand process scheduling. "
        "Course Outcomes: Explain deadlocks and memory management. Textbook: Silberschatz. "
        "Question Paper Max Marks: 70. Part-A Answer any five questions."
    )
    ok_th, reason_th = is_valid_resume(theory_txt)
    assert not ok_th and "lecture notes" in reason_th.lower()

    valid_txt = (
        "Aarav Sharma | aarav@example.com\n"
        "Education: B.Tech IT, CGPA: 8.6\n"
        "Technical Skills: Python, SQL, PyTorch, Docker\n"
        "Projects: Built an ML classifier.\n"
        "Experience: 1 year internship."
    )
    ok_res, _ = is_valid_resume(valid_txt)
    assert ok_res


def test_app_headless_and_no_forbidden_ui_terms():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"App raised exception on load: {at.exception}"

    # Pass login gate via Continue as Guest
    guest_btns = [b for b in at.button if "Guest" in b.label]
    if guest_btns:
        guest_btns[0].click().run()
        assert not at.exception, f"App raised exception after Guest login: {at.exception}"

    # Click Analyze and match careers
    analyze_btns = [b for b in at.button if "Analyze" in b.label]
    assert analyze_btns, "Analyze button not found"
    analyze_btns[0].click().run()
    assert not at.exception, f"App raised exception after Analyze: {at.exception}"

    # Check rendered markdown/caption for forbidden backend terms
    rendered_text = " ".join(
        [m.value for m in at.markdown] + [c.value for c in at.caption]
    ).lower()
    for forbidden in ("selftest", "api key", "stack trace", "gcn", "gmf", "minilm", "tf-idf"):
        assert forbidden not in rendered_text, f"Forbidden term '{forbidden}' found in UI!"
