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
    import numpy, pandas, sklearn, pdfplumber, docx  # noqa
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


print("CareerAI self-test\n" + "-" * 40)
for n, f in [("Python packages", t_imports), ("Knowledge graph loads", t_kg), ("Skill normalisation", t_resolve),
             ("Career ranking", t_rank), ("RAG retrieval", t_rag), ("Resume parsing", t_resume),
             ("Offline explanation", t_llm_offline), ("LLM connectivity (optional)", t_llm_online)]:
    check(n, f)
print("-" * 40)
print("ALL CHECKS PASSED - you are ready to run:  python -m streamlit run app.py" if all(results)
      else "SOME CHECKS FAILED - fix the FAIL lines above before the demo.")
sys.exit(0 if all(results) else 1)
