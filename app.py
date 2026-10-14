"""
app.py - CareerAI: Explainable Career Recommendation (Knowledge Graph + RAG + LLM)

Run:   python -m streamlit run app.py
"""

import html
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="CareerAI", page_icon="🎓", layout="centered",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- imports of our modules
try:
    import llm
    import rag
    from kg import get_kg
    from recommender import rank_careers, rank_careers_fused
    from resume_parser import extract_text, parse_resume
    from services_gap import skill_gap_table, learning_roadmap
    from report_pdf import build_pdf
except Exception as _e:                                    # pragma: no cover
    st.error(f"Could not load the project modules: {_e}\n\nRun the app from inside the CareerAI "
             f"folder after `pip install -r requirements.txt`.")
    st.stop()

# --------------------------------------------------------------------------- styling
st.markdown("""
<style>
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    .hero {background: linear-gradient(135deg, #1a2f4e 0%, #1e5799 100%); border-radius: 14px;
           padding: 1.8rem 1.6rem 1.4rem; color: white; text-align: center; margin-bottom: 1.4rem;}
    .hero h1 {font-size: 2.1rem; margin: 0 0 .3rem; color: white;}
    .hero p {font-size: .98rem; opacity: .9; margin: 0; color: white;}
    .hero small {font-size: .75rem; opacity: .7; color: white;}
    .section-label {font-size: .75rem; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase;
                    color: #6b7280; margin: 1.4rem 0 .5rem;}
    .career-card {background: white; border-radius: 12px; padding: 1rem 1.3rem; margin: .5rem 0 .3rem;
                  box-shadow: 0 1px 6px rgba(0,0,0,.08); border-left: 4px solid #1e5799; color: #1f2933;}
    .career-card h3 {margin: 0 0 .4rem; font-size: 1.1rem; color: #1a2f4e;}
    .badge {display: inline-block; font-size: .72rem; font-weight: 700; padding: .2rem .65rem;
            border-radius: 20px; margin: .15rem .15rem .15rem 0;}
    .b-blue {background: #e8f0fe; color: #1e5799;} .b-green {background: #e6f4ea; color: #1e7e34;}
    .b-orange {background: #fff3e0; color: #b45309;} .b-red {background: #fce8e6; color: #c0392b;}
    .b-grey {background: #eef0f3; color: #4b5563;}
    .evidence {background: #ffffff; border-left: 3px solid #9ca3af; border-radius: 6px; padding: .6rem .9rem;
               font-size: .84rem; color: #374151; margin: .4rem 0;}
    .note {background: #fff8e1; border: 1px solid #ffe082; border-radius: 8px; padding: .5rem .9rem;
           font-size: .8rem; color: #7a5200; margin-top: .6rem;}
    .stButton > button {background: #1e5799; color: white; border: none; border-radius: 8px;
                        padding: .6rem 1.4rem; font-weight: 600; width: 100%;}
    .stButton > button:hover {background: #1a4a80; color: white;}
    .stButton > button:disabled {background: #c7ccd4; color: #fff;}
</style>
""", unsafe_allow_html=True)

esc = html.escape


def badges(names, cls):
    return "".join(f'<span class="badge {cls}">{esc(str(n))}</span>' for n in names)


@st.cache_resource(show_spinner=False)
def load_kg():
    return get_kg()


KG = load_kg()
VOCAB = KG.vocabulary()

# --------------------------------------------------------------------------- hero
st.markdown("""
<div class="hero">
  <h1>🎓 CareerAI</h1>
  <p>Explainable career recommendation · Knowledge Graph · RAG · LLM</p>
  <small>MGIT · Dept. of IT · Batch IT-26-01 &nbsp;|&nbsp; M. Pranuthi &amp; T. Navadeep</small>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    engine_options = ["Ollama (local)", "Offline (no API key needed)", "Gemini", "Claude"]
    # Default order preference: Ollama -> Gemini/Claude if key set -> Offline
    default_idx = 0
    if not (llm.provider_status("ollama").startswith("Ollama connected")):
        if llm.env_key("gemini"):
            default_idx = 2
        elif llm.env_key("claude"):
            default_idx = 3
        else:
            default_idx = 1
    engine = st.selectbox("Explanation engine (LLM module)",
                          engine_options, index=default_idx)
    provider_map = {
        "Ollama (local)": "ollama",
        "Offline (no API key needed)": "offline",
        "Gemini": "gemini",
        "Claude": "claude",
    }
    provider = provider_map[engine]
    api_key = ""
    if provider in ("gemini", "claude"):
        api_key = st.text_input(f"{engine} API key", type="password",
                                help="Or set the GEMINI_API_KEY / ANTHROPIC_API_KEY environment variable.")
    st.caption(llm.provider_status(provider, api_key))

    w_demand = st.slider("India demand weight", 0.0, 0.5, 0.25, 0.05,
                         help="How strongly the India job-market demand prior influences the ranking "
                              "(the 'India re-weighting' of this project). 0 = skills only.")
    beta = st.slider("Skill-demand reweighting beta", 0.0, 1.0, 0.5, 0.1,
                     help="Weight multiplier for technology edges: weight * (1 + beta * frequency). "
                          "Source: " + KG.demand_source + ". 0 = manual prior only.")
    st.caption(f"Demand data source: **{esc(KG.demand_source)}**")
    alpha = st.slider("Fusion weight alpha (GCN vs GMF)", 0.0, 1.0, 0.6, 0.05,
                      help="Weight given to GCN (graph embeddings) vs GMF (collaborative filtering on skills). "
                           "1.0 = pure GCN, 0.0 = pure GMF, 0.6 = recommended hybrid.")
    hours_per_week = st.slider("Study hours per week", 5, 30, 10, 5,
                               help="Used to scale the learning roadmap phase length. "
                                    "10 h/w ≈ 2 weeks per phase; 5 h/w ≈ 4 weeks per phase.")
    backend = "tfidf"
    _chroma_ok = rag.chroma_available()
    _minilm_ok = rag.minilm_available()
    _backend_opts = ["TF-IDF (default, offline)"]
    if _minilm_ok:
        _backend_opts.append("MiniLM (in-memory, neural)")
    if _chroma_ok:
        _backend_opts.append("ChromaDB (persistent, neural)")
    if len(_backend_opts) > 1:
        _sel = st.selectbox(
            "RAG retrieval backend",
            _backend_opts,
            index=0,
            help="ChromaDB / MiniLM need `pip install -r requirements-full.txt`. "
                 "Run `python scripts/index_documents.py` to build the ChromaDB index.",
        )
        if "ChromaDB" in _sel:
            backend = "chroma"
        elif "MiniLM" in _sel:
            backend = "minilm"
    else:
        st.caption("RAG retrieval: TF-IDF. Run `pip install -r requirements-full.txt` for ChromaDB / MiniLM.")

    st.markdown("---")
    stt = KG.stats()
    st.markdown(f"**Knowledge graph (O*NET)**  \n{stt['occupations']} IT occupations · "
                f"{stt['technologies']} technologies · {stt['triplets']:,} triplets")


# --------------------------------------------------------------------------- helpers
def split_custom(text: str):
    return [t.strip() for t in str(text).replace("\n", ",").split(",") if t.strip()]


def run_recommendation(profile: dict, skills: list, explicit_skills: bool = False, alpha: float = 0.6, beta: float = 0.5):
    """Compute everything for the top-3 careers and return a plain dict (stored in session_state)."""
    resolved = KG.resolve_skills(skills)
    svec = KG.student_vector(resolved)
    ranked_all = rank_careers_fused(svec, top_k=None, alpha=alpha, w_demand=w_demand, beta=beta)
    top = ranked_all[:3]
    active_mode = top[0].get("mode", "GCN + GMF (trained on synthetic data)") if top else "Baseline (not trained)"
    skills_profile = dict(profile)
    skills_profile["skills"] = sorted({KG.split_key(k)[1] for k in resolved["direct"]})
    cards = []
    for rec in top:
        career = rec["career"]
        matched = KG.matched_entities(career, svec)
        gap = KG.skill_gap(career, svec, n=8)
        evidence, idx = rag.retrieve_for_career(
            career, [m["name"] for m in matched if m["type"] == "tech"], [g["name"] for g in gap],
            top_k=5, backend=backend)
        info = {"description": KG.occ_info[career]["description"],
                "knowledge": KG.top_knowledge(career, 4), "skills": KG.top_skills(career, 4)}
        scores = {"match": rec["match_score"], "content": rec["content_score"],
                  "graph": rec["graph_score"], "demand": rec["india_demand"]}
        gap_table = skill_gap_table(career, svec, KG, explicit_skills=explicit_skills)
        roadmap = learning_roadmap(career, gap_table, hours_per_week)
        text, source = llm.generate_explanation(skills_profile, career, info, evidence, matched, gap,
                                                scores, provider=provider, api_key=api_key,
                                                gap_table=gap_table)
        dot = KG.subgraph_dot(profile.get("name", "You") or "You",
                              [m for m in matched if m["type"] == "tech"], career, gap)
        cards.append({"rec": rec, "matched": matched, "gap": gap, "evidence": evidence, "info": info,
                      "explanation": text, "source": source, "dot": dot,
                      "core": KG.core_stack(career, 15),
                      "gap_table": gap_table, "roadmap": roadmap})
    return {"profile": profile, "skills": skills, "resolved": resolved, "cards": cards,
            "all": ranked_all, "w_demand": w_demand, "hours_per_week": hours_per_week,
            "alpha": alpha, "beta": beta, "mode": active_mode,
            "demand_source": KG.demand_source,
            "rag_label": idx.label, "rag_note": idx.note}


def build_report(res: dict) -> str:
    p = res["profile"]
    lines = ["CareerAI - Career Recommendation Report", "=" * 40,
             f"Student : {p.get('name', 'Student')}", f"CGPA    : {p.get('gpa') or 'n/a'}",
             f"Skills  : {', '.join(res['skills'])}", ""]
    for c in res["cards"]:
        r = c["rec"]
        lines += [f"#{r['rank']}  {r['career']}",
                  f"   Match {r['match_score']:.0%} | skill similarity {r['content_score']:.0%} | "
                  f"graph affinity {r['graph_score']:.0%} | India demand {r['india_demand']:.0%}",
                  f"   You have : {', '.join(m['name'] for m in c['matched'][:8]) or '-'}",
                  f"   To learn : {', '.join(g['name'] for g in c['gap'][:8]) or '-'}", "",
                  c["explanation"].replace("**", ""), "", "-" * 40, ""]
    lines.append("Note: India demand is a manually estimated prior; job postings are a sample corpus.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- tabs
tab_main, tab_about = st.tabs(["🎯 Recommender", "🧠 How it works"])

with tab_main:
    st.markdown('<div class="section-label">Step 1 — Your profile</div>', unsafe_allow_html=True)
    mode = st.radio("Input method", ["📁 Upload resume", "✍️ Enter manually"], horizontal=True,
                    label_visibility="collapsed")

    profile = {"name": "Student", "gpa": 0.0, "experience_years": 0}
    skills = []

    if mode.startswith("📁"):
        up = st.file_uploader("Resume (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"])
        if up is not None:
            raw = extract_text(up, filename=up.name)
            if raw.startswith("ERROR"):
                st.error(raw)
            else:
                parsed = parse_resume(raw)
                profile = {"name": parsed["name"], "gpa": parsed["gpa"],
                           "experience_years": parsed["experience_years"]}
                st.success(f"Resume read — hello, **{parsed['name']}**!")
                c1, c2, c3 = st.columns(3)
                c1.metric("CGPA", f"{parsed['gpa']:.1f}" if parsed["gpa"] else "n/a")
                c2.metric("Skills detected", len(parsed["skills"]))
                c3.metric("Experience", f"{parsed['experience_years']:g} yr")
                with st.expander("📄 Extracted text (verify)"):
                    st.text(raw[:1500] + ("…" if len(raw) > 1500 else ""))
                options = sorted(set(parsed["skills"]) | set(VOCAB), key=str.lower)
                skills = st.multiselect("Detected skills — edit if needed", options,
                                        default=parsed["skills"], key=f"skills_{up.name}_{up.size}")
                extra = st.text_input("Add other skills (comma separated)", key=f"extra_{up.name}_{up.size}")
                skills = list(dict.fromkeys(skills + split_custom(extra)))
        else:
            st.info("Upload a resume to auto-detect your skills, or switch to **Enter manually**. "
                    "A sample resume is included in the `samples` folder.")
    else:
        profile["name"] = st.text_input("Your name", value="Student") or "Student"
        sel = st.multiselect("Select your skills & tools", VOCAB, default=["Python", "SQL", "Git"])
        custom = st.text_input("Other skills (comma separated)",
                               placeholder="e.g. Machine Learning, Flutter, Communication")
        c1, c2 = st.columns(2)
        profile["gpa"] = c1.slider("CGPA", 0.0, 10.0, 7.5, 0.1)
        exp_label = c2.selectbox("Experience", ["Fresher", "1 yr", "2 yrs", "3+ yrs"])
        profile["experience_years"] = {"Fresher": 0, "1 yr": 1, "2 yrs": 2, "3+ yrs": 3}[exp_label]
        skills = list(dict.fromkeys(sel + split_custom(custom)))

    # ---- how the skills were understood by the Knowledge Graph
    resolved = KG.resolve_skills(skills) if skills else None
    n_recognised = (len(resolved["direct"]) + len(resolved["concept"])) if resolved else 0
    if resolved:
        with st.expander(f"🔗 How your skills map onto the Knowledge Graph "
                         f"({len(resolved['mapping'])} of {len(skills)} recognised)"):
            for raw_s, targets, kind in resolved["mapping"]:
                if kind == "concept":
                    st.markdown(f"- **{esc(raw_s)}** → concept, partial credit for: {esc(', '.join(targets[:6]))}")
                elif kind == "fuzzy":
                    st.markdown(f"- **{esc(raw_s)}** → closest match: {esc(', '.join(targets[:3]))}")
                else:
                    st.markdown(f"- **{esc(raw_s)}** → {esc(', '.join(targets[:3]))}")
            if resolved["unmatched"]:
                st.markdown("Not in the O*NET knowledge graph (ignored): "
                            + ", ".join(f"`{u}`" for u in resolved["unmatched"]))

    # ---- Step 2
    st.markdown('<div class="section-label">Step 2 — Get recommendations</div>', unsafe_allow_html=True)
    go = st.button("🎯 Recommend careers", disabled=(n_recognised == 0))
    if n_recognised == 0:
        st.caption("Add at least one skill that the knowledge graph recognises to continue.")

    if go and n_recognised > 0:
        # explicit_skills = True when user used the manual entry or explicitly picked from multiselect
        _explicit = (mode.startswith("✍️") or (mode.startswith("📁") and skills))
        try:
            with st.spinner("Ranking careers, retrieving job-market evidence, writing explanations…"):
                st.session_state["results"] = run_recommendation(profile, skills, explicit_skills=_explicit, alpha=alpha, beta=beta)
        except Exception as e:                                         # never show a traceback in a demo
            st.session_state.pop("results", None)
            st.error(f"Something went wrong while computing the recommendation: {type(e).__name__}: {e}")

    # ---- Results (read from session_state so they survive widget interactions)
    res = st.session_state.get("results")
    if res:
        st.markdown("---")
        pname = res["profile"].get("name", "Student")
        st.markdown(f'<div class="section-label">Top 3 career matches for {esc(pname)}</div>',
                    unsafe_allow_html=True)
        active_mode = res.get("mode", "GCN + GMF (trained on synthetic data)")
        active_alpha = res.get("alpha", 0.6)
        active_demand_source = res.get("demand_source", KG.demand_source)
        active_beta = res.get("beta", 0.5)
        st.caption(f"**Recommendation Mode:** `{esc(active_mode)}` &nbsp;|&nbsp; "
                   f"**Fusion weight α (GCN):** {active_alpha:.2f} &nbsp;|&nbsp; **(1 - α) GMF:** {1.0 - active_alpha:.2f} &nbsp;|&nbsp; "
                   f"**Demand source:** `{esc(active_demand_source)}` (β={active_beta:.1f})")
        for c in res["cards"]:
            r = c["rec"]
            final_val = r.get("final_score", r["match_score"])
            left, mid, right = st.columns([5, 2, 2])
            left.markdown(f"**#{r['rank']} &nbsp; {esc(r['career'])}**")
            mid.markdown(f"Match **{final_val:.0%}**")
            right.markdown(f"India demand **{r['india_demand']:.0%}**")
            st.progress(float(min(max(final_val, 0.0), 1.0)))
        st.caption(f"Score calculation = {active_alpha:.2f} × GCN score + {1.0 - active_alpha:.2f} × GMF score. "
                   "Change the fusion weight α in the sidebar to re-balance graph structure vs skill collaborative filtering.")

        for c in res["cards"]:
            r, info = c["rec"], c["info"]
            core_n = len(c["core"])
            have_core = sum(1 for k in c["core"] if any(m["name"] == k["name"] for m in c["matched"]))
            gcn_val = r.get("gcn_score", r.get("content_score", 0.0))
            gmf_val = r.get("gmf_score", r.get("graph_score", 0.0))
            final_val = r.get("final_score", r.get("match_score", 0.0))
            st.markdown(f"""<div class="career-card"><h3>#{r['rank']} &nbsp; {esc(r['career'])}</h3>
{badges([f"Match {r['match_score']:.0%}"], 'b-blue')}{badges([f"Final Fused {final_val:.0%}"], 'b-blue')}{badges([f"GCN Score {gcn_val:.0%}"], 'b-green')}{badges([f"GMF Score {gmf_val:.0%}"], 'b-grey')}{badges([f"India demand {r['india_demand']:.0%} ({r.get('demand_source', active_demand_source)})"], 'b-orange')}
</div>""", unsafe_allow_html=True)

            with st.expander(f"🔍 Full breakdown — {r['career']}", expanded=(r["rank"] == 1)):
                m1, m2, m3 = st.columns(3)
                m1.metric("Core-stack coverage", f"{r['readiness']:.0%}")
                m2.metric("Core techs you know", f"{have_core}/{core_n}")
                m3.metric("Skills to learn", len(c["gap"]))
                st.caption(info["description"])

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**✅ Your skills used by this career**")
                    names = [m["name"] + ("" if m["credit"] >= 1.0 else " (via concept)") for m in c["matched"][:10]]
                    if names:
                        st.markdown(badges(names, "b-green"), unsafe_allow_html=True)
                    else:
                        st.caption("No direct overlap yet — a good chance to start.")
                with col2:
                    st.markdown("**📌 Core technologies to learn next**")
                    if c["gap"]:
                        st.markdown(badges([g["name"] for g in c["gap"][:8]], "b-red"), unsafe_allow_html=True)
                        st.caption("Ranked by O*NET 'In Demand' and 'Hot Technology' flags.")
                    else:
                        st.success("You already know this career's core stack!")

                st.markdown("**🕸️ Knowledge-graph path (why this career)**")
                try:
                    st.graphviz_chart(c["dot"])
                except Exception:
                    st.caption("Graph view unavailable in this environment.")

                # ---- Skill-gap table ----------------------------------------
                st.markdown("**📋 Skill-gap analysis**")
                if c.get("gap_table"):
                    import pandas as _pd
                    _df_gap = _pd.DataFrame([
                        {k: v for k, v in row.items() if k != "Type"}
                        for row in c["gap_table"]
                    ])
                    # Colour-code Status column with a styler
                    _status_colors = {
                        "Possessed": "background-color:#e6f4ea;color:#1e7e34",
                        "Needs improvement": "background-color:#fff3e0;color:#b45309",
                        "Missing": "background-color:#fce8e6;color:#c0392b",
                        "Unknown - needs verification": "background-color:#f3f4f6;color:#4b5563",
                    }
                    def _style_status(val):
                        return _status_colors.get(val, "")
                    # Pandas >= 2.1 deprecated applymap in favor of map
                    _styler = _df_gap.style
                    if hasattr(_styler, "map"):
                        _styled_df = _styler.map(_style_status, subset=["Status"])
                    else:
                        _styled_df = _styler.applymap(_style_status, subset=["Status"])
                    try:
                        st.dataframe(_styled_df, width="stretch", hide_index=True)
                    except TypeError:
                        st.dataframe(_styled_df, use_container_width=True, hide_index=True)
                    if not res.get("explicit_skills"):
                        st.caption(
                            "ℹ️ *Status 'Unknown – needs verification' means the skill was not found in your "
                            "resume text — it does not prove you lack it. Use the manual entry mode or add the "
                            "skill to the multiselect to get a definitive 'Missing' or 'Possessed' label.*"
                        )
                else:
                    st.caption("Skill-gap table unavailable.")

                # ---- Learning roadmap ---------------------------------------
                st.markdown(f"**🗺️ Learning roadmap — {esc(r['career'])}** "
                            f"({res.get('hours_per_week', 10)} h/week)")
                if c.get("roadmap"):
                    for phase in c["roadmap"]:
                        with st.expander(
                            f"Phase {phase['phase']}: {phase['label']} — {phase['goal']}",
                            expanded=(phase["phase"] == 1),
                        ):
                            st.markdown(f"**🎯 Goal:** {phase['goal']}")
                            st.markdown("**🛠️ Core skills this phase:** " +
                                        ", ".join(f"`{s}`" for s in phase["core_skills"]))
                            st.markdown(f"**💻 Project:** {phase['project']}")
                            st.markdown("**📝 Practice tasks:**")
                            for task in phase["practice_tasks"]:
                                st.markdown(f"  - {task}")
                            st.markdown(f"**🗂️ Portfolio task:** {phase['portfolio_task']}")
                            st.markdown(f"**✅ Milestone:** _{phase['milestone']}_")
                else:
                    st.caption("Roadmap unavailable.")

                st.markdown("**📰 Job-market evidence retrieved (RAG)**")
                if c["evidence"]:
                    _source_type_badge = {
                        "sample":   ("b-grey",   "sample"),
                        "imported": ("b-blue",   "imported"),
                        "onet":     ("b-green",  "O*NET"),
                    }
                    for e in c["evidence"][:5]:
                        _st = str(e.get("source_type", "sample"))
                        _badge_cls, _badge_lbl = _source_type_badge.get(_st, ("b-grey", _st))
                        _source_name = esc(e.get("source", ""))
                        _loc = esc(e.get("location", ""))
                        _company = esc(e.get("company_type", ""))
                        _meta_parts = [p for p in [_company, _loc] if p]
                        _meta = " · ".join(_meta_parts)
                        st.markdown(
                            f'<div class="evidence">'
                            f'<b>{esc(e["title"])}</b>'
                            + (f' · {_meta}' if _meta else '')
                            + f' &nbsp;<span class="badge {_badge_cls}">{_badge_lbl}</span>'
                            + (f'<br><span style="font-size:.75rem;color:#6b7280">'  
                               f'source: {_source_name}</span>' if _source_name else '')
                            + f' &nbsp;<span class="badge b-grey">sim {e["score"]:.2f}</span><br>'
                            + (f'<i>{esc(e["skills"])}</i><br>' if e.get("skills") else '')
                            + f'{esc(e["description"][:300])}</div>',
                            unsafe_allow_html=True)
                else:
                    st.caption("No evidence retrieved.")

                st.markdown("**🤖 AI career counsellor**")
                st.markdown(c["explanation"])
                st.caption(f"Generated by: {c['source']}")

        st.markdown(
            '<div class="note"><b>Data notes.</b> Careers, skills and technologies come from O*NET. '
            'The India demand index is a <b>manual estimate</b> (the project\'s re-weighting prior) and the '
            f'job postings are a <b>sample corpus</b> ({esc(res["rag_label"])}) — replace '
            '<code>data/job_postings.csv</code> with real Naukri/LinkedIn data for the final system.</div>',
            unsafe_allow_html=True)
        if res.get("rag_note"):
            st.caption(res["rag_note"])

        with st.expander("📊 Full ranking of all 24 careers"):
            df = pd.DataFrame([{"Rank": a["rank"], "Career": a["career"],
                                "Match %": round(a.get("final_score", a["match_score"]) * 100, 1),
                                "GCN Score %": round(a.get("gcn_score", a["content_score"]) * 100, 1),
                                "GMF Score %": round(a.get("gmf_score", a["graph_score"]) * 100, 1),
                                "India demand %": round(a["india_demand"] * 100, 1)} for a in res["all"]])
            st.dataframe(df)

        with st.expander("🔬 Model details (GCN + GMF evaluation on SYNTHETIC data)"):
            metrics_path = os.path.join(os.path.dirname(__file__), "models", "metrics.json")
            if os.path.exists(metrics_path):
                import json
                with open(metrics_path, "r", encoding="utf-8") as _mf:
                    _mdata = json.load(_mf)
                st.warning(f"⚠️ **SYNTHETIC DATA WARNING**: {_mdata.get('warning', 'Metrics evaluated on synthetic student data.')}")
                st.json(_mdata)
            else:
                st.info("No trained models/metrics.json found.")

        st.download_button("📄 Download PDF report", data=build_pdf(res),
                           file_name=f"{res['profile'].get('name', 'career')}_report.pdf",
                           mime="application/pdf")

with tab_about:
    st.markdown("""
### Pipeline

**Student profile → Knowledge Graph → Recommendation → RAG → LLM → Skill-gap & guidance**
""")
    st.graphviz_chart("""
digraph P {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="filled,rounded", fillcolor="#e8f0fe", color="#1e5799", fontname="Helvetica", fontsize=11];
  edge [color="#6b7a90"];
  A [label="Student profile\\n(resume / manual)"];
  B [label="Knowledge Graph\\nO*NET: occupations,\\nskills, knowledge,\\nsoftware"];
  C [label="Career recommendation\\nskill similarity +\\nGCN-style propagation +\\nIndia demand prior"];
  D [label="RAG\\nretrieve job-market\\nevidence"];
  E [label="LLM\\nexplanation +\\n30-day plan"];
  F [label="Skill gap &\\nguidance"];
  A -> B -> C -> D -> E -> F;
}
""")
    st.markdown(f"""
### What each module does

| Module (review slides) | Implementation in this prototype |
|---|---|
| Student Profile Module | `resume_parser.py` — PDF/DOCX/TXT text extraction; rule-based extraction of name, CGPA, experience and skills using the KG vocabulary |
| Knowledge Graph Module | `kg.py` + `data/kg_edges.csv` — O*NET graph with **{stt['occupations']} occupations**, **{stt['technologies']} technologies** and **{stt['triplets']:,} triplets** (`HAS_SKILL`, `HAS_KNOWLEDGE`, `USES_SOFTWARE`, `USES_TECHNOLOGY`, `IS_A`); edge weights are O*NET importance scores |
| Career Recommendation Module | `recommender.py` — IDF-weighted skill similarity + parameter-free GCN-style graph propagation + India demand prior |
| RAG Module | `rag.py` — vector index over job postings; query = career + matched + missing skills |
| LLM Module | `llm.py` — Gemini / Claude (optional) or an offline KG-grounded explainer |
| Skill-Gap & Guidance Module | `kg.skill_gap()` — missing core technologies ranked by O*NET In-Demand / Hot-Technology flags, plus a 30-day action plan |

### Prototype vs. final system

- **GCN + GMF → prototype scoring.** The final system trains a GCN on the knowledge graph and a GMF
  on student–career interactions. This prototype uses the *same graph structure* with parameter-free
  normalised message passing (no training data needed) and an India-demand prior in place of GMF.
- **India demand index** is a manually assigned estimate, not yet computed from scraped postings.
- **Job postings** are a small *sample* corpus (`data/job_postings.csv`) used to demonstrate retrieval.
- The knowledge graph covers O*NET technologies only, so very new tools (e.g. FastAPI, Flutter) are reported as "not in the graph".
""")

st.markdown("---")
st.markdown("<center><small>CareerAI prototype · MGIT Dept. of IT · M. Pranuthi (23261A1239) &amp; "
            "T. Navadeep (23261A1263) · Batch IT-26-01</small></center>", unsafe_allow_html=True)