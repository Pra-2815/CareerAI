"""
app.py - CareerAI: Personalized Career Guidance & Learning Roadmap Platform
Run: python -m streamlit run app.py
"""

import datetime
import html
import json
import math
import os
import pandas as pd
import streamlit as st

# Prevent HuggingFace Hub network retries from stalling local MiniLM/ChromaDB loads
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

st.set_page_config(
    page_title="CareerAI",
    page_icon="ðŸŽ¯",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    import auth_store
    import llm
    import rag
    from kg import get_kg
    from profile_signals import (
        INTEREST_DOMAIN_MAP,
        apply_profile_signals,
        build_augmented_student_vector,
        counterfactual_gains,
    )
    from progress_store import (
        get_completed_skills,
        make_profile_id,
        set_skill_completed,
    )
    from recommender import rank_careers_fused
    from report_pdf import build_pdf
    from resume_parser import extract_text, is_valid_resume, parse_resume
    from services_gap import learning_roadmap, rich_gap_details, skill_gap_table
except Exception as _e:
    st.error("Unable to start CareerAI right now. Please check your installation and try again.")
    st.stop()

# â”€â”€â”€ DESIGN SYSTEM & RESPONSIVE SAAS STYLES â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
st.html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --primary: #2563EB;
  --navy: #0B1B3F;
  --accent: #7C3AED;
  --success: #16A34A;
  --warning: #F59E0B;
  --danger: #DC2626;
  --surface: #FFFFFF;
  --canvas: #F6F8FC;
  --border: #E5E9F2;
  --muted: #64748B;
  --text: #0F172A;
  --shadow: 0 2px 10px rgba(11, 27, 63, 0.05);
}

* { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  font-size: 14.5px;
  color: var(--text);
  background-color: var(--canvas) !important;
}

#MainMenu, footer, header[data-testid="stHeader"], .stDeployButton, [data-testid="stToolbar"] {
  visibility: hidden !important;
  height: 0 !important;
  min-height: 0 !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
  padding: 1rem 1.5rem 2.5rem !important;
  max-width: 1200px !important;
  margin: 0 auto !important;
  width: 100% !important;
}

/* â”€â”€ Sidebar â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
section[data-testid="stSidebar"] {
  background-color: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
  width: 290px !important;
  min-width: 290px !important;
}
section[data-testid="stSidebar"] > div { width: 290px !important; }
section[data-testid="stSidebar"] .block-container { padding: 1.25rem 1.1rem !important; }
section[data-testid="stSidebar"] hr { margin: 1rem 0 !important; border-color: var(--border) !important; }

.sb-brand {
  display: flex; align-items: center; gap: 10px;
  padding-bottom: 0.9rem; border-bottom: 1px solid var(--border); margin-bottom: 1rem;
}
.sb-brand-name { font-size: 1.25rem; font-weight: 800; color: var(--navy); letter-spacing: -0.4px; line-height: 1.1; }
.sb-brand-tag { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
.sb-section-title {
  font-size: 0.74rem; font-weight: 700; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--muted); margin-bottom: 0.5rem; display: block;
}

/* â”€â”€ Hero Banner â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.mini-hero {
  background: linear-gradient(135deg, var(--surface) 0%, #EFF6FF 100%);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.25rem 1.5rem;
  margin-bottom: 1.25rem;
  box-shadow: var(--shadow);
}
.mini-hero-inner { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }
.mini-title { font-size: 1.6rem; font-weight: 800; color: var(--navy); letter-spacing: -0.5px; margin-bottom: 0.25rem; line-height: 1.2; }
.mini-subtitle { font-size: 0.92rem; color: var(--muted); line-height: 1.45; margin: 0; max-width: 680px; }
.mini-chips { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.mini-chip {
  background: var(--surface); border: 1px solid var(--border); color: var(--text);
  font-size: 0.8rem; font-weight: 600; padding: 5px 11px; border-radius: 9999px;
}

/* â”€â”€ 3-Step Flow Indicator â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.flow-bar {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 0.65rem 1rem; margin-bottom: 1.25rem; box-shadow: var(--shadow);
}
.flow-step {
  display: inline-flex; align-items: center; gap: 7px; font-size: 0.84rem;
  font-weight: 600; color: var(--muted); padding: 4px 10px; border-radius: 8px;
}
.flow-step.active { background: #EFF6FF; color: var(--primary); font-weight: 700; }
.flow-num {
  display: inline-flex; align-items: center; justify-content: center;
  width: 20px; height: 20px; border-radius: 9999px; font-size: 0.75rem;
  background: var(--border); color: var(--text); font-weight: 700;
}
.flow-step.active .flow-num { background: var(--primary); color: #FFFFFF; }
.flow-arrow { color: var(--muted); font-size: 0.85rem; }

/* â”€â”€ Section Headers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.step-header { display: flex; align-items: center; gap: 10px; margin: 1.25rem 0 0.75rem; }
.step-badge {
  display: inline-flex; align-items: center; justify-content: center;
  width: 28px; height: 28px; border-radius: 8px; background: var(--primary);
  color: #FFFFFF; font-size: 0.85rem; font-weight: 700;
}
.step-heading { font-size: 1.15rem; font-weight: 700; color: var(--navy); letter-spacing: -0.25px; }
.panel-section-title { font-size: 1rem; font-weight: 700; color: var(--navy); margin-bottom: 0.6rem; }

/* â”€â”€ Badges & Chips â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.badge {
  display: inline-block; padding: 3px 10px; border-radius: 9999px;
  font-size: 0.78rem; font-weight: 600; margin: 2px 4px 2px 0; line-height: 1.4;
}
.b-blue   { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
.b-indigo { background: #EEF2FF; color: #4338CA; border: 1px solid #C7D2FE; }
.b-green  { background: #F0FDF4; color: #15803D; border: 1px solid #BBF7D0; }
.b-amber  { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.b-red    { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.b-slate  { background: #F8FAFC; color: #475569; border: 1px solid #E2E8F0; }
.b-violet { background: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }
.b-cyan   { background: #ECFEFF; color: #0E7490; border: 1px solid #A5F3FC; }
.delta-pill {
  display: inline-block; padding: 2px 8px; border-radius: 9999px;
  background: #DCFCE7; color: #15803D; border: 1px solid #86EFAC;
  font-size: 0.76rem; font-weight: 700; margin-left: 6px;
}

/* â”€â”€ Career Match Cards & Circular Ring â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.match-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 1.25rem; box-shadow: var(--shadow); transition: transform 0.15s ease, box-shadow 0.15s ease;
  display: flex; flex-direction: column; gap: 10px;
}
.match-card.top-rank { border: 1.5px solid var(--primary); }
.match-card:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(11, 27, 63, 0.08); }
.match-card-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
.match-card-title { font-size: 1.06rem; font-weight: 700; color: var(--navy); line-height: 1.3; margin-top: 4px; }
.match-why { font-size: 0.84rem; color: var(--muted); line-height: 1.45; margin: 0; }
.ring-wrap { position: relative; width: 58px; height: 58px; flex-shrink: 0; }
.ring-wrap svg { transform: rotate(-90deg); width: 58px; height: 58px; }
.ring-val {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-size: 0.85rem; font-weight: 800; color: var(--navy);
}
.match-card-tags { display: flex; flex-wrap: wrap; gap: 4px; }

/* â”€â”€ Summary Strip, Gap Cards, Evidence Cards â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.mode-strip {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 0.65rem 1rem; font-size: 0.88rem; color: var(--muted);
  margin-bottom: 1rem; display: flex; flex-wrap: wrap; gap: 1.25rem; align-items: center;
}
.mode-strip b { color: var(--navy); }
.gap-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 0.95rem 1.15rem; margin-bottom: 0.65rem;
}
.ev-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 0.95rem 1.15rem; margin-bottom: 0.65rem; }
.ev-title { font-size: 0.92rem; font-weight: 700; color: var(--navy); display: flex; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 0.25rem; }
.ev-meta { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.35rem; }
.ev-body { font-size: 0.85rem; color: var(--text); line-height: 1.45; }

/* â”€â”€ Buttons & Metrics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.stButton > button {
  background: var(--primary) !important; color: #FFFFFF !important; border: none !important;
  border-radius: 10px !important; padding: 0.6rem 1.15rem !important; font-size: 0.92rem !important;
  font-weight: 600 !important; transition: all 0.15s ease !important; width: 100% !important;
}
.stButton > button:hover { background: #1D4ED8 !important; transform: translateY(-1px) !important; }
.stButton > button:disabled { background: var(--border) !important; color: var(--muted) !important; transform: none !important; }

[data-testid="metric-container"] {
  background: var(--surface) !important; border: 1px solid var(--border) !important;
  border-radius: 12px !important; padding: 0.85rem 1rem !important;
}
[data-testid="stMetricValue"] { font-size: 1.45rem !important; font-weight: 800 !important; color: var(--navy) !important; }
[data-testid="stMetricLabel"] { font-size: 0.74rem !important; font-weight: 700 !important; text-transform: uppercase !important; color: var(--muted) !important; }

/* â”€â”€ Tabs & About Cards â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; border-bottom: 1px solid var(--border) !important; }
.stTabs [data-baseweb="tab"] { padding: 0.6rem 1.1rem !important; font-size: 0.92rem !important; font-weight: 600 !important; color: var(--muted) !important; }
.stTabs [aria-selected="true"] { color: var(--primary) !important; font-weight: 700 !important; border-bottom: 2px solid var(--primary) !important; }

.pipe-step {
  background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--primary);
  border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 0.75rem;
}
.pipe-step h4 { font-size: 1rem; font-weight: 700; color: var(--navy); margin: 0 0 0.2rem; }
.pipe-step .pipe-mod { font-size: 0.78rem; font-weight: 700; color: var(--primary); margin-bottom: 0.3rem; }
.pipe-step p { font-size: 0.88rem; color: var(--muted); line-height: 1.5; margin: 0; }

/* â”€â”€ Footer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
.app-footer {
  text-align: center; padding: 1.5rem 0 0.75rem; color: var(--muted);
  font-size: 0.8rem; border-top: 1px solid var(--border); margin-top: 2rem;
}

@media (max-width: 768px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding: 0.75rem 0.9rem 2rem !important; }
  .mini-hero { padding: 1rem 1.1rem; }
  .mini-title { font-size: 1.3rem; }
}
</style>""")

esc = html.escape


def badges(names, cls):
    return "".join(f'<span class="badge {cls}">{esc(str(n))}</span>' for n in names)


def svg_ring(pct: float, color: str = "#2563EB") -> str:
    pct_c = max(0.0, min(1.0, float(pct)))
    r = 24
    circ = 2 * math.pi * r
    dash = circ * pct_c
    return (
        f'<div class="ring-wrap">'
        f'<svg viewBox="0 0 58 58">'
        f'<circle cx="29" cy="29" r="{r}" fill="none" stroke="#E5E9F2" stroke-width="5"/>'
        f'<circle cx="29" cy="29" r="{r}" fill="none" stroke="{color}" stroke-width="5" '
        f'stroke-dasharray="{dash:.1f} {circ:.1f}" stroke-linecap="round"/>'
        f'</svg>'
        f'<div class="ring-val">{pct_c:.0%}</div>'
        f'</div>'
    )


def svg_radar_chart(careers_metrics: list[dict]) -> str:
    """Render an offline inline SVG radar chart comparing 2-3 careers across 4 axes."""
    axes = [
        ("Skill match", "skill_match"),
        ("Growth potential", "growth"),
        ("Market demand", "demand"),
        ("Readiness", "readiness"),
    ]
    cx, cy, max_r = 160, 145, 95
    angles = [-math.pi / 2 + i * (2 * math.pi / len(axes)) for i in range(len(axes))]
    palette = ["#2563EB", "#7C3AED", "#16A34A"]

    grid = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(
            f"{cx + max_r * frac * math.cos(a):.1f},{cy + max_r * frac * math.sin(a):.1f}"
            for a in angles
        )
        grid.append(f'<polygon points="{pts}" fill="none" stroke="#E5E9F2" stroke-width="1"/>')

    axis_lines = []
    labels = []
    for (lbl, _), a in zip(axes, angles):
        x2 = cx + max_r * math.cos(a)
        y2 = cy + max_r * math.sin(a)
        axis_lines.append(f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#CBD5E1" stroke-width="1"/>')
        lx = cx + (max_r + 22) * math.cos(a)
        ly = cy + (max_r + 16) * math.sin(a)
        anchor = "middle"
        if math.cos(a) > 0.3:
            anchor = "start"
        elif math.cos(a) < -0.3:
            anchor = "end"
        labels.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="11" font-weight="600" fill="#475569">{esc(lbl)}</text>')

    polys = []
    legend = []
    for idx, cm in enumerate(careers_metrics[:3]):
        col = palette[idx % len(palette)]
        pts = []
        for (_, key), a in zip(axes, angles):
            val = max(0.05, min(1.0, float(cm.get(key, 0.0))))
            pts.append(f"{cx + max_r * val * math.cos(a):.1f},{cy + max_r * val * math.sin(a):.1f}")
        polys.append(f'<polygon points="{" ".join(pts)}" fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-width="2.2"/>')
        legend.append(f'<span class="badge" style="background:{col}18;color:{col};border:1px solid {col}55;">{esc(cm["career"])}</span>')

    return (
        f'<div style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:0.75rem;text-align:center;">'
        f'<svg viewBox="0 0 340 290" style="max-width:340px;width:100%;height:auto;">'
        f'{"".join(grid)}{"".join(axis_lines)}{"".join(polys)}{"".join(labels)}'
        f'</svg>'
        f'<div style="margin-top:4px;">{"".join(legend)}</div>'
        f'</div>'
    )


@st.cache_resource(show_spinner=False)
def load_kg():
    return get_kg()


KG = load_kg()
VOCAB = KG.vocabulary()
stt = KG.stats()

# Catalog of known courses & certifications from data/courses_certs.csv
KNOWN_CERT_LABELS = []
for _ent, _entries in getattr(KG, "courses_certs", {}).items():
    for _e in _entries:
        KNOWN_CERT_LABELS.append(f"{_e['title']} ({_e['provider']})")
KNOWN_CERT_LABELS = sorted(set(KNOWN_CERT_LABELS))

# â”€â”€â”€ DEDICATED LOGIN / SIGN UP GATE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if "auth_user" not in st.session_state:
    st.html("""
    <div style="max-width:460px;margin:1.5rem auto 1rem;text-align:center;">
      <div style="display:inline-flex;align-items:center;justify-content:center;width:52px;height:52px;border-radius:14px;background:#EFF6FF;border:1px solid #BFDBFE;margin-bottom:0.75rem;">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>
      </div>
      <div style="font-size:1.75rem;font-weight:800;color:#0B1B3F;letter-spacing:-0.5px;">Welcome to CareerAI</div>
      <div style="font-size:0.92rem;color:#64748B;margin-top:4px;">Sign in or create an account to save your career roadmap &amp; skill progress.</div>
    </div>
    """)
    _, auth_col, _ = st.columns([1, 1.35, 1])
    with auth_col:
        with st.container(border=True):
            t_in, t_up = st.tabs(["Sign in", "Create account"])
            with t_in:
                u_in = st.text_input("Username", key="gate_li_user", placeholder="Enter your username")
                p_in = st.text_input("Password", type="password", key="gate_li_pass", placeholder="Enter your password")
                if st.button("Sign in to CareerAI", key="gate_li_btn"):
                    ok, u_obj, msg = auth_store.authenticate_user(u_in, p_in)
                    if ok:
                        st.session_state["auth_user"] = u_obj
                        st.rerun()
                    else:
                        st.error(msg)
            with t_up:
                su_name = st.text_input("Full name", key="gate_su_name", placeholder="e.g. Aarav Sharma")
                su_user = st.text_input("Username", key="gate_su_user", placeholder="Choose a username (min 3 chars)")
                su_pass = st.text_input("Password", type="password", key="gate_su_pass", placeholder="Choose a password (min 4 chars)")
                if st.button("Create account & continue", key="gate_su_btn"):
                    ok, msg = auth_store.register_user(su_user, su_pass, su_name)
                    if ok:
                        st.session_state["auth_user"] = {
                            "username": su_user.strip().lower(),
                            "full_name": (su_name or su_user).strip(),
                        }
                        st.rerun()
                    else:
                        st.error(msg)
            st.markdown("---")
            if st.button("Continue as Guest", key="gate_guest_btn"):
                st.session_state["auth_user"] = {"username": "guest", "full_name": "Guest Student"}
                st.rerun()
    st.stop()

# â”€â”€â”€ HERO BANNER â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
st.html(f"""
<div class="mini-hero">
  <div class="mini-hero-inner">
    <div>
      <div class="mini-title">CareerAI</div>
      <div class="mini-subtitle">
        Discover your best-fit IT career paths, explore real Indian job market demand, and follow a personalized learning plan.
      </div>
    </div>
    <div class="mini-chips">
      <span class="mini-chip">{stt['occupations']} career paths</span>
      <span class="mini-chip">{stt['technologies']:,} skills</span>
      <span class="mini-chip">1,400+ live job listings</span>
    </div>
  </div>
</div>
""")

# â”€â”€â”€ SIDEBAR â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
_provider = "template"
_api_key = ""
_backend = "tfidf"
_alpha = 0.45

with st.sidebar:
    st.html("""
    <div class="sb-brand">
      <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>
      <div>
        <div class="sb-brand-name">CareerAI</div>
        <div class="sb-brand-tag">Smart Career Planner</div>
      </div>
    </div>
    """)

    st.html('<span class="sb-section-title">Account</span>')
    auth_user = st.session_state.get("auth_user")
    st.success(f"Signed in as **{esc(auth_user['full_name'])}**")
    if st.button("Sign out", key="sb_signout"):
        for _k in ("auth_user", "results", "resume_preview", "draft_projects", "draft_internships", "draft_custom_certs", "chat_history"):
            st.session_state.pop(_k, None)
        st.rerun()

    st.markdown("---")
    st.html('<span class="sb-section-title">Preferences</span>')
    resp_lang = st.selectbox(
        "Language",
        ["English", "à°¤à±†à°²à±à°—à± (Telugu)", "à¤¹à¤¿à¤¨à¥à¤¦à¥€ (Hindi)"],
        index=0,
        key="resp_lang_sb",
        help="Applies to career explanations and Career Counsellor replies.",
    )
    hours_per_week = st.slider(
        "Weekly study hours", 5, 30, 10, 5,
        help="Recalculates your weekly learning roadmap duration.",
    )
    high_demand_focus = st.toggle(
        "Prioritize High-Demand Skills",
        value=True,
        help="Prioritizes high-demand roles and orders missing skills by job listing frequency.",
    )
    w_demand = 0.25 if high_demand_focus else 0.10
    beta = 0.5 if high_demand_focus else 0.2

    st.markdown("---")
    st.html('<span class="sb-section-title">How to use</span>')
    st.markdown(
        "1. **Add your profile** via resume upload or manual entry.\n"
        "2. **Review your top 3 careers** with demand, salary, and skill gaps.\n"
        "3. **Tick completed skills** to watch your match score and plan update."
    )

# â”€â”€â”€ PRESETS & HELPERS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
MANUAL_PRESETS = {
    "Custom Profile": {
        "skills": ["Python", "SQL", "Git"],
        "interests": [],
        "certs": [],
        "projects": [],
        "internships": [],
        "goal": "",
    },
    "AI & Machine Learning Student": {
        "skills": ["Python", "PyTorch", "TensorFlow", "Scikit-learn", "pandas", "SQL", "FastAPI", "Git"],
        "interests": ["AI & Machine Learning"],
        "certs": ["TensorFlow Developer Professional Certificate (DeepLearning.AI)"],
        "projects": [{
            "title": "Resume Screening NLP Classifier",
            "description": "Built a text classification pipeline with Scikit-learn and FastAPI.",
            "tech_stack": ["Python", "Scikit-learn", "FastAPI"],
            "tech_text": "NLP, RESTful API",
            "link": "",
        }],
        "internships": [],
        "goal": "Become an entry-level Machine Learning Engineer building applied AI services.",
    },
    "Full-Stack Web Developer": {
        "skills": ["HTML", "CSS", "JavaScript", "TypeScript", "React", "Node.js", "PostgreSQL", "Git"],
        "interests": ["Full-Stack & Web"],
        "certs": ["Meta Front-End Developer (React) (Meta / Coursera)"],
        "projects": [{
            "title": "Campus Placement Tracker Portal",
            "description": "Developed a React and Node.js web portal backed by PostgreSQL.",
            "tech_stack": ["React", "Node.js", "PostgreSQL"],
            "tech_text": "TypeScript, RESTful API",
            "link": "",
        }],
        "internships": [],
        "goal": "Join a product team as a Full-Stack Developer.",
    },
    "Cloud & DevOps Engineer": {
        "skills": ["Docker", "Kubernetes", "AWS", "Linux", "Bash", "Jenkins CI", "IBM Terraform", "Git"],
        "interests": ["Cloud & DevOps"],
        "certs": ["AWS Certified Solutions Architect - Associate (Amazon Web Services)"],
        "projects": [{
            "title": "Automated CI/CD Microservice Deployment",
            "description": "Containerized APIs with Docker and deployed to Kubernetes via Jenkins CI.",
            "tech_stack": ["Docker", "Kubernetes", "Jenkins CI"],
            "tech_text": "AWS, Linux",
            "link": "",
        }],
        "internships": [],
        "goal": "Work as a DevOps or Cloud Engineer automating reliable deployments.",
    },
    "Data & BI Analyst": {
        "skills": ["SQL", "Python", "pandas", "Microsoft Power BI", "Tableau", "Snowflake"],
        "interests": ["Data Engineering & BI"],
        "certs": ["Microsoft Certified: Power BI Data Analyst Associate (PL-300) (Microsoft Learn)"],
        "projects": [{
            "title": "Retail Sales & Churn Dashboard",
            "description": "Analyzed customer cohorts in SQL and built executive Power BI reports.",
            "tech_stack": ["SQL", "Microsoft Power BI", "pandas"],
            "tech_text": "Tableau",
            "link": "",
        }],
        "internships": [],
        "goal": "Start as a Data or Business Intelligence Analyst.",
    },
}


def split_custom(t):
    return [x.strip() for x in str(t).replace("\n", ",").split(",") if x.strip()]


def demand_tier(val: float) -> str:
    if val >= 0.85:
        return "High"
    if val >= 0.70:
        return "Medium"
    return "Growing"


def extract_salary_hint(evidence: list) -> str:
    for e in evidence or []:
        ct = str(e.get("company_type", ""))
        if any(tok in ct.lower() for tok in ("p.a", "lpa", "inr", "000")):
            parts = [p.strip() for p in ct.split("Â·") if any(k in p.lower() for k in ("p.a", "lpa", "000"))]
            if parts:
                return parts[0]
    return "Information unavailable"


def filter_evidence_by_prefs(evidence: list, pref_locations: list) -> list:
    if not pref_locations:
        return evidence
    locs_low = {l.lower() for l in pref_locations}
    def _score(e):
        eloc = str(e.get("location", "")).lower()
        hit = 1 if any(l in eloc for l in locs_low) else 0
        return (-hit, -float(e.get("score", 0.0)))
    return sorted(evidence, key=_score)


def run_career_analysis(profile: dict, base_skills: list[str], extra_completed: list[str], explicit_skills: bool, baseline_scores: dict | None = None):
    # Merge completed skills without double-counting
    merged_skills = list(dict.fromkeys(list(base_skills) + list(extra_completed)))
    svec, all_skill_names = build_augmented_student_vector(merged_skills, profile, KG)
    if not svec:
        return None

    ranked_all = rank_careers_fused(svec, top_k=None, alpha=_alpha, w_demand=w_demand, beta=beta)
    ranked_all = apply_profile_signals(ranked_all, profile, KG)

    # Track baseline scores (before completed-skill checkboxes) for real delta calculation
    if baseline_scores is None:
        base_vec_only, _ = build_augmented_student_vector(base_skills, profile, KG)
        base_ranked = rank_careers_fused(base_vec_only, top_k=None, alpha=_alpha, w_demand=w_demand, beta=beta)
        base_ranked = apply_profile_signals(base_ranked, profile, KG)
        baseline_scores = {r["career"]: float(r.get("final_score", r["match_score"])) for r in base_ranked}

    top = ranked_all[:3]
    sp = dict(profile)
    sp["skills"] = all_skill_names

    cards = []
    for rec in top:
        career = rec["career"]
        matched = KG.matched_entities(career, svec)
        gap = KG.skill_gap(career, svec, n=8)
        raw_ev, idx = rag.retrieve_for_career(
            career,
            [m["name"] for m in matched if m["type"] == "tech"],
            [g["name"] for g in gap],
            top_k=5,
            backend=_backend,
        )
        evidence = filter_evidence_by_prefs(raw_ev, profile.get("preferred_locations", []))
        info = {
            "description": KG.occ_info[career]["description"],
            "knowledge": KG.top_knowledge(career, 4),
            "skills": KG.top_skills(career, 4),
        }
        scores = {
            "match": rec["match_score"],
            "content": rec["content_score"],
            "graph": rec["graph_score"],
            "demand": rec["india_demand"],
        }
        gap_table = skill_gap_table(
            career, svec, KG,
            explicit_skills=explicit_skills,
            completed_skills=extra_completed,
            prioritize_high_demand=high_demand_focus,
        )
        gap_rich = rich_gap_details(
            career, svec, KG,
            explicit_skills=explicit_skills,
            n_rows=18,
            completed_skills=extra_completed,
            prioritize_high_demand=high_demand_focus,
        )
        roadmap = learning_roadmap(career, gap_table, hours_per_week)
        expl_struct = llm.generate_structured_explanation(
            sp, career, info, evidence, matched, gap, scores, KG,
            provider=_provider, api_key=_api_key, gap_table=gap_table, language=resp_lang,
        )
        text = expl_struct.get("summary", "")
        source = expl_struct.get("source", "Offline")
        cur_score = float(rec.get("final_score", rec["match_score"]))
        prev_score = float(baseline_scores.get(career, cur_score))
        delta_pct = round((cur_score - prev_score) * 100.0, 1)

        cards.append({
            "rec": rec,
            "matched": matched,
            "gap": gap,
            "evidence": evidence,
            "info": info,
            "explanation": text,
            "expl_struct": expl_struct,
            "source": source,
            "core": KG.core_stack(career, 15),
            "gap_table": gap_table,
            "gap_rich": gap_rich,
            "roadmap": roadmap,
            "delta_pct": delta_pct,
            "salary_hint": extract_salary_hint(evidence),
            "what_if": counterfactual_gains(svec, career, KG, top_n=3, rank_fn=lambda sv, top_k=None: rank_careers_fused(sv, top_k=top_k, alpha=_alpha, w_demand=w_demand, beta=beta)),
        })

    return {
        "profile": profile,
        "skills": base_skills,
        "svec": svec,
        "explicit_skills": explicit_skills,
        "cards": cards,
        "all": ranked_all,
        "baseline_scores": baseline_scores,
        "w_demand": w_demand,
        "hours_per_week": hours_per_week,
        "alpha": _alpha,
        "beta": beta,
        "high_demand_focus": high_demand_focus,
        "rag_label": "Real Indian job listings",
    }


# â”€â”€â”€ DRAFT PROFILE STATE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if "draft_projects" not in st.session_state:
    st.session_state["draft_projects"] = []
if "draft_internships" not in st.session_state:
    st.session_state["draft_internships"] = []
if "draft_custom_certs" not in st.session_state:
    st.session_state["draft_custom_certs"] = []

# â”€â”€â”€ TABS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
tab_main, tab_chat, tab_about = st.tabs([
    "Find My Career",
    "Career Counsellor",
    "About CareerAI",
])

with tab_main:
    _res_cur = st.session_state.get("results")
    _s1_cls = "flow-step" if _res_cur else "flow-step active"
    _s2_cls = "flow-step active" if _res_cur else "flow-step"
    _s3_cls = "flow-step active" if _res_cur else "flow-step"
    st.html(f"""
    <div class="flow-bar">
      <span class="{_s1_cls}"><span class="flow-num">1</span> Your profile</span>
      <span class="flow-arrow">&rarr;</span>
      <span class="{_s2_cls}"><span class="flow-num">2</span> Your top careers</span>
      <span class="flow-arrow">&rarr;</span>
      <span class="{_s3_cls}"><span class="flow-num">3</span> Your plan</span>
    </div>
    """)

    st.html("""
    <div class="step-header">
      <span class="step-badge">1</span>
      <span class="step-heading">Your Profile &amp; Skills</span>
    </div>
    """)

    mode = st.radio(
        "How would you like to add your profile?",
        ["Enter manually", "Upload resume"],
        horizontal=True,
        label_visibility="collapsed",
    )

    profile: dict = {
        "name": "Student",
        "gpa": 0.0,
        "experience_years": 0.0,
        "projects_list": [],
        "internships_list": [],
        "custom_certs": [],
    }
    base_skills: list[str] = []
    preset_interests: list[str] = []
    preset_certs: list[str] = []
    parsed_ready = True

    if mode == "Upload resume":
        up = st.file_uploader(
            "Upload your resume (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
        )
        if up is not None:
            raw_txt = extract_text(up, filename=up.name)
            if raw_txt.startswith("ERROR"):
                st.session_state.pop("resume_preview", None)
                st.error("We couldn't read that file. Please try another text-based PDF, DOCX, or TXT resume.")
                parsed_ready = False
            else:
                ok_res, reason_res = is_valid_resume(raw_txt)
                if not ok_res:
                    st.session_state.pop("resume_preview", None)
                    st.error(reason_res)
                    parsed_ready = False
                else:
                    parsed = parse_resume(raw_txt)
                    st.session_state["resume_preview"] = {
                        "name": parsed.get("name", "Student") or "Student",
                        "gpa": float(parsed.get("gpa", 0.0) or 0.0),
                        "experience_years": float(parsed.get("experience_years", 0.0) or 0.0),
                        "skills": list(parsed.get("skills", [])),
                        "raw_preview": raw_txt[:1000] + ("â€¦" if len(raw_txt) > 1000 else ""),
                    }
                    rp = st.session_state["resume_preview"]
                    st.success(f"Valid resume detected for **{esc(rp['name'])}** ({len(rp['skills'])} skills found). Review below and click **Apply to profile**.")
                    with st.expander("Preview extracted resume details", expanded=True):
                        st.markdown(f"**Name:** {esc(rp['name'])} Â· **CGPA:** {rp['gpa']:.1f} Â· **Experience:** {rp['experience_years']:g} yr(s)")
                        st.markdown("**Detected skills:** " + (", ".join(f"`{s}`" for s in rp["skills"][:15]) or "_None_"))
                        st.text(rp["raw_preview"])
                    st.session_state["prof_name"] = rp["name"]
                    st.session_state["prof_gpa"] = rp["gpa"] if rp["gpa"] > 0 else 7.5
                    st.session_state["prof_tech_skills"] = rp["skills"]
                    st.session_state["resume_applied"] = True
                    profile["name"] = rp["name"]
                    profile["gpa"] = rp["gpa"]
                    profile["experience_years"] = rp["experience_years"]
                    base_skills = list(rp["skills"])
        else:
            st.session_state.pop("resume_preview", None)
            st.session_state.pop("resume_applied", None)
            st.info("Drop a PDF, DOCX, or TXT resume above, or switch to **Enter manually**.")
            parsed_ready = False

    use_manual_overrides = False
    if mode == "Upload resume" and parsed_ready:
        st.success(f"Ready to analyze directly from **{esc(profile['name'])}**'s resume ({len(base_skills)} skills).")
        col_go, col_ov = st.columns([1.2, 2])
        if col_go.button("Analyze and match careers", key="analyze_resume_direct_btn", disabled=(len(base_skills) == 0)):
            _au = st.session_state.get("auth_user")
            profile_id = f"user_{_au['username']}" if _au else make_profile_id(profile)
            saved_completed = get_completed_skills(profile_id)
            try:
                with st.spinner("Analysing your resume..."):
                    res_obj = run_career_analysis(profile, base_skills, saved_completed, bool(base_skills))
                    if res_obj:
                        res_obj["profile_id"] = profile_id
                        st.session_state["results"] = res_obj
                        st.session_state["selected_career_idx"] = 0
                        st.rerun()
            except Exception:
                st.error("Something went wrong during career analysis. Please check your resume and try again.")
        use_manual_overrides = col_ov.checkbox(
            "Edit or add manual details (sections A-G)",
            value=False,
            key="use_manual_overrides_cb",
        )

    if mode == "Enter manually" or (mode == "Upload resume" and parsed_ready and use_manual_overrides):
        if mode == "Enter manually":
            preset_col1, preset_col2 = st.columns([2, 1])
            preset_name = preset_col1.selectbox(
                "Load an example profile (optional)",
                list(MANUAL_PRESETS.keys()),
                key="manual_preset_sel",
            )
            p_cfg = MANUAL_PRESETS[preset_name]
            if preset_col2.button("Apply example", key="apply_preset_btn"):
                st.session_state["draft_projects"] = list(p_cfg["projects"])
                st.session_state["draft_internships"] = list(p_cfg["internships"])
                st.session_state["preset_applied"] = preset_name
                st.rerun()

            active_preset = MANUAL_PRESETS.get(st.session_state.get("preset_applied", preset_name), p_cfg)
            base_skills = list(active_preset["skills"])
            preset_interests = list(active_preset["interests"])
            preset_certs = list(active_preset["certs"])

        # Shared Editable Multi-Section Form (A - H)
        col_left, col_right = st.columns([1.15, 1], gap="large")

        with col_left:
            # A. About you
            with st.expander("A. Personal & Academic Information", expanded=True):
                c_name, c_grad = st.columns([2, 1])
                profile["name"] = c_name.text_input("Full name", value=profile["name"], key="prof_name") or "Student"
                profile["grad_year"] = c_grad.selectbox(
                    "Graduation year",
                    ["2025", "2026", "2027", "2028", "Graduated"],
                    index=1,
                    key="prof_grad",
                )
                c_deg, c_br = st.columns(2)
                profile["degree"] = c_deg.selectbox(
                    "Education / Degree",
                    ["B.Tech / B.E.", "M.Tech / M.S.", "BCA", "MCA", "B.Sc", "Other"],
                    key="prof_deg",
                )
                profile["branch"] = c_br.selectbox(
                    "Branch / Department",
                    ["IT", "CSE", "AI & Data Science", "ECE", "EEE", "Mech", "Civil", "Other"],
                    key="prof_branch",
                )
                profile["gpa"] = st.slider(
                    "Academic performance (CGPA or equivalent 0â€“10)",
                    0.0, 10.0, float(profile["gpa"] or 7.5), 0.1,
                    key="prof_gpa",
                )

            # C. Certifications
            with st.expander("C. Certifications & Courses", expanded=False):
                profile["certifications"] = st.multiselect(
                    "Select completed certifications or courses",
                    KNOWN_CERT_LABELS,
                    default=[c for c in preset_certs if c in KNOWN_CERT_LABELS],
                    key="prof_certs",
                )
                st.caption("Add your own certification:")
                cc1, cc2, cc3, cc4 = st.columns([2, 1.5, 1, 0.8])
                c_new_name = cc1.text_input("Certification name", key="cc_name", placeholder="e.g. AWS Cloud")
                c_new_prov = cc2.text_input("Provider", key="cc_prov", placeholder="e.g. Coursera")
                c_new_lvl = cc3.selectbox("Level", ["Beginner", "Intermediate", "Advanced"], key="cc_lvl")
                if cc4.button("Add", key="cc_add_btn") and c_new_name.strip():
                    st.session_state["draft_custom_certs"].append({
                        "name": c_new_name.strip(),
                        "provider": c_new_prov.strip() or "Information unavailable",
                        "level": c_new_lvl,
                    })
                    st.rerun()
                for ci, cc in enumerate(st.session_state["draft_custom_certs"]):
                    rc1, rc2 = st.columns([5, 1])
                    rc1.markdown(f"- **{esc(cc['name'])}** ({esc(cc['provider'])}, {esc(cc['level'])})")
                    if rc2.button("Remove", key=f"cc_rm_{ci}"):
                        st.session_state["draft_custom_certs"].pop(ci)
                        st.rerun()
                profile["custom_certs"] = list(st.session_state["draft_custom_certs"])

            # D. Projects
            with st.expander(f"D. Projects ({len(st.session_state['draft_projects'])}/6)", expanded=False):
                if len(st.session_state["draft_projects"]) < 6:
                    if st.button("Add project", key="add_proj_btn"):
                        st.session_state["draft_projects"].append({
                            "title": "", "description": "", "tech_stack": [], "tech_text": "", "link": ""
                        })
                        st.rerun()
                for pi, proj in enumerate(st.session_state["draft_projects"]):
                    st.markdown(f"**Project {pi + 1}**")
                    proj["title"] = st.text_input("Project title", value=proj.get("title", ""), key=f"p_title_{pi}", placeholder="e.g. Smart Traffic Classifier")
                    proj["description"] = st.text_area("Description", value=proj.get("description", ""), key=f"p_desc_{pi}", height=68, placeholder="What you built and the outcome")
                    proj["tech_stack"] = st.multiselect("Technologies used", VOCAB, default=[t for t in proj.get("tech_stack", []) if t in VOCAB], key=f"p_tech_{pi}")
                    proj["tech_text"] = st.text_input("Skills demonstrated (comma-separated)", value=proj.get("tech_text", ""), key=f"p_sk_{pi}", placeholder="e.g. REST API, Model Evaluation")
                    proj["link"] = st.text_input("Project link (optional)", value=proj.get("link", ""), key=f"p_lnk_{pi}")
                    if st.button("Remove project", key=f"rm_proj_{pi}"):
                        st.session_state["draft_projects"].pop(pi)
                        st.rerun()
                profile["projects_list"] = list(st.session_state["draft_projects"])

            # E. Internships
            with st.expander(f"E. Internships & Experience ({len(st.session_state['draft_internships'])}/4)", expanded=False):
                if len(st.session_state["draft_internships"]) < 4:
                    if st.button("Add internship", key="add_intern_btn"):
                        st.session_state["draft_internships"].append({
                            "company": "", "role": "", "months": 2, "tech_text": "", "summary": ""
                        })
                        st.rerun()
                for ii, intern in enumerate(st.session_state["draft_internships"]):
                    st.markdown(f"**Internship {ii + 1}**")
                    ic1, ic2, ic3 = st.columns([2, 2, 1])
                    intern["company"] = ic1.text_input("Company name", value=intern.get("company", ""), key=f"in_comp_{ii}")
                    intern["role"] = ic2.text_input("Role", value=intern.get("role", ""), key=f"in_role_{ii}")
                    intern["months"] = ic3.number_input("Months", min_value=0, max_value=60, value=int(intern.get("months", 2)), key=f"in_mo_{ii}")
                    intern["tech_text"] = st.text_input("Technologies used", value=intern.get("tech_text", ""), key=f"in_tech_{ii}")
                    intern["summary"] = st.text_area("Skills learned / work done", value=intern.get("summary", ""), key=f"in_sum_{ii}", height=68)
                    if st.button("Remove internship", key=f"rm_intern_{ii}"):
                        st.session_state["draft_internships"].pop(ii)
                        st.rerun()
                profile["internships_list"] = list(st.session_state["draft_internships"])

            # F. Achievements & Links
            with st.expander("F. Achievements & Links (optional)", expanded=False):
                profile["achievements"] = st.text_area(
                    "Hackathons, competitions, publications, or open-source contributions (one per line)",
                    height=72,
                    key="prof_ach",
                )
                l1, l2, l3 = st.columns(3)
                profile["github"] = l1.text_input("GitHub", key="prof_gh", placeholder="github.com/...")
                profile["linkedin"] = l2.text_input("LinkedIn", key="prof_li", placeholder="linkedin.com/in/...")
                profile["portfolio"] = l3.text_input("Portfolio", key="prof_pf", placeholder="https://...")

        with col_right:
            # B. Skills & Proficiency
            with st.expander("B. Technical, Tool & Soft Skills", expanded=True):
                opts = sorted(set(base_skills) | set(VOCAB), key=str.lower)
                chosen_tech = st.multiselect(
                    "Technical skills",
                    opts,
                    default=base_skills if base_skills else ["Python", "SQL", "Git"],
                    key="prof_tech_skills",
                )
                tool_opts = [t for t in ["Git", "Docker", "Figma", "Microsoft Excel", "Linux", "Kubernetes", "Jenkins CI", "Postman"] if t in opts or t in VOCAB]
                chosen_tools = st.multiselect(
                    "Tools & platforms",
                    sorted(set(tool_opts) | {"Git", "Docker", "Figma", "Microsoft Excel"}),
                    default=[],
                    key="prof_tools",
                )
                soft_skills = st.multiselect(
                    "Soft skills",
                    ["Communication", "Leadership", "Teamwork", "Problem Solving", "Critical Thinking"],
                    default=[],
                    key="prof_soft",
                )
                custom_skills_txt = st.text_input(
                    "Additional skills (comma-separated)",
                    placeholder="e.g. FastAPI, Machine Learning, Terraform",
                    key="prof_custom_skills",
                )
                final_skills = list(dict.fromkeys(chosen_tech + chosen_tools + soft_skills + split_custom(custom_skills_txt)))

                # Proficiency for top 5 chosen skills
                prof_map = {}
                if chosen_tech:
                    st.caption("Proficiency for your top skills:")
                    for sk in chosen_tech[:5]:
                        prof_map[sk] = st.select_slider(
                            sk,
                            options=["Beginner", "Intermediate", "Advanced"],
                            value="Intermediate",
                            key=f"prof_lvl_{sk}",
                        )
                profile["proficiency"] = prof_map

            # G. Career Preferences
            with st.expander("G. Career Preferences", expanded=True):
                profile["interests"] = st.multiselect(
                    "Interested domains",
                    list(INTEREST_DOMAIN_MAP.keys()),
                    default=preset_interests,
                    key="prof_interests",
                )
                profile["preferred_techs"] = st.multiselect(
                    "Preferred technologies",
                    opts,
                    default=[],
                    key="prof_pref_techs",
                )
                c_wt, c_sal = st.columns(2)
                profile["work_type"] = c_wt.selectbox(
                    "Preferred work type",
                    ["Any", "Product company", "Service company", "Startup", "Core", "Government", "Research"],
                    key="prof_work_type",
                )
                profile["expected_lpa"] = c_sal.slider("Expected starting salary (LPA)", 3, 30, (5, 12), key="prof_lpa")
                c_loc, c_rel = st.columns([2, 1])
                profile["preferred_locations"] = c_loc.multiselect(
                    "Preferred locations",
                    ["Bengaluru", "Hyderabad", "Pune", "Chennai", "Delhi NCR", "Mumbai", "Remote"],
                    default=[],
                    key="prof_locs",
                )
                profile["relocate"] = c_rel.toggle("Willing to relocate", value=True, key="prof_reloc")
                profile["career_goal"] = st.text_input(
                    "Short career goal (optional)",
                    placeholder="e.g. Build scalable backend systems in a product startup",
                    key="prof_goal",
                )

            # Live Profile Strength Meter
            resolved_prev = KG.resolve_skills(final_skills) if final_skills else {"direct": {}, "concept": {}}
            n_rec = len(resolved_prev["direct"]) + len(resolved_prev["concept"])
            n_proj = len([p for p in profile.get("projects_list", []) if p.get("title")])
            n_int = len([i for i in profile.get("internships_list", []) if i.get("company") or i.get("role")])
            n_cert = len(profile.get("certifications", [])) + len(profile.get("custom_certs", []))

            strength = 20 if profile.get("name", "Student") != "Student" else 10
            strength += min(35, n_rec * 5)
            strength += min(20, n_proj * 10)
            strength += min(15, n_int * 15)
            strength += min(10, n_cert * 5)
            strength = min(100, strength)

            hint = ""
            if n_proj < 2:
                hint = "Add 2 projects to improve accuracy."
            elif not profile.get("interests"):
                hint = "Select interested domains to personalize your matches."
            else:
                hint = "Great profile strength!"
            st.caption(f"Profile strength: **{strength}%** Â· {hint}")
            st.progress(strength / 100.0)

            go = st.button("Analyze and match careers", disabled=(n_rec == 0), key="analyze_btn")
            if n_rec == 0:
                st.warning("Please enter at least one recognized technical skill to run career analysis.")

        if go and n_rec > 0:
            _explicit = (mode == "Enter manually") or bool(final_skills)
            _au = st.session_state.get("auth_user")
            profile_id = f"user_{_au['username']}" if _au else make_profile_id(profile)
            saved_completed = get_completed_skills(profile_id)
            try:
                with st.spinner("Analysing your profile..."):
                    res_obj = run_career_analysis(profile, final_skills, saved_completed, _explicit)
                    if res_obj:
                        res_obj["profile_id"] = profile_id
                        st.session_state["results"] = res_obj
                        st.session_state["selected_career_idx"] = 0
                        st.rerun()
            except Exception as _err:
                st.error("Something went wrong during career analysis. Please check your inputs and try again.")

    # â”€â”€ STEP 2 & 3: RESULTS PAGE & LEARNING PLAN â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    res = st.session_state.get("results")
    if res:
        prof = res["profile"]
        profile_id = res.get("profile_id") or make_profile_id(prof)
        all_completed = get_completed_skills(profile_id)

        n_sk_cnt = len(res["svec"])
        n_pr_cnt = len([p for p in prof.get("projects_list", []) if p.get("title")])
        n_ct_cnt = len(prof.get("certifications", [])) + len(prof.get("custom_certs", []))

        st.html("""
        <div class="step-header">
          <span class="step-badge">2</span>
          <span class="step-heading">Your Top Career Recommendations</span>
        </div>
        """)

        st.html(
            f'<div class="mode-strip">'
            f'<span>Based on <b>{n_sk_cnt} skills</b>, <b>{n_pr_cnt} projects</b>, <b>{n_ct_cnt} certifications</b></span>'
            f'<span>Study plan: <b>{hours_per_week} hrs/week</b></span>'
            f'<span>Priority mode: <b>{"High-demand skills first" if high_demand_focus else "Standard skill order"}</b></span>'
            f'</div>'
        )

        # 3 Career Cards
        cards = res["cards"]
        card_cols = st.columns(len(cards) if cards else 1, gap="medium")
        for idx, c in enumerate(cards):
            r = c["rec"]
            fv = float(r.get("final_score", r["match_score"]))
            delta_pct = float(c.get("delta_pct", 0.0))
            delta_html = f'<span class="delta-pill">+{delta_pct:.1f}%</span>' if delta_pct > 0 else ""
            top_cls = "match-card top-rank" if idx == 0 else "match-card"
            ring_col = "#2563EB" if idx == 0 else ("#7C3AED" if idx == 1 else "#16A34A")
            d_tier = demand_tier(r["india_demand"])
            fits_badge = badges(["Fits your preferences"], "b-indigo") if r.get("fits_preferences") else ""
            reasons_short = [m["name"] for m in c["matched"][:3]]

            with card_cols[idx]:
                st.html(f"""
                <div class="{top_cls}">
                  <div class="match-card-top">
                    <div>
                      <span class="badge b-blue">Rank #{r['rank']}</span>{delta_html}
                      <div class="match-card-title">{esc(r['career'])}</div>
                    </div>
                    {svg_ring(fv, ring_col)}
                  </div>
                  <p class="match-why">{esc(c['expl_struct']['summary'][:120])}</p>
                  <div class="match-card-tags">
                    {badges(reasons_short, 'b-green') if reasons_short else ''}
                    {badges([f"Demand: {d_tier}", f"Readiness {r['readiness']:.0%}"], 'b-amber')}
                    {fits_badge}
                  </div>
                </div>
                """)
                st.caption(f"Typical salary: {c['salary_hint']}")
                st.progress(float(min(max(r["readiness"], 0.0), 1.0)))
                if st.button(f"View full plan", key=f"view_plan_btn_{idx}"):
                    st.session_state["selected_career_idx"] = idx

        st.markdown("---")
        sel_idx = min(int(st.session_state.get("selected_career_idx", 0)), max(0, len(cards) - 1))
        if cards:
            c = cards[sel_idx]
            r = c["rec"]
            career_name = r["career"]
            fv = float(r.get("final_score", r["match_score"]))

            st.html(f"""
            <div class="step-header">
              <span class="step-badge">3</span>
              <span class="step-heading">Career Plan: {esc(career_name)}</span>
            </div>
            """)

            d_t1, d_t2, d_t3, d_t4, d_t5, d_t6 = st.tabs([
                "Why this fits",
                "Skills to learn",
                "Learning plan",
                "Real job listings",
                "Practice Interview",
                "ATS Resume Bullets",
            ])

            with d_t1:
                expl = c["expl_struct"]
                if expl.get("verified_pct", 0) > 80:
                    st.html(f'<span class="badge b-green">Verified against real job listings Â· {expl["verified_pct"]:.0f}%</span>')
                st.markdown(f"**Summary:** {expl.get('summary', '')}")
                for item in expl.get("reasons", []):
                    st.markdown(f"- {item['text']} &nbsp; `{item['evidence']}`")
                if expl.get("next_steps"):
                    st.markdown("**Recommended next steps:**")
                    for si, stp in enumerate(expl["next_steps"], 1):
                        st.markdown(f"{si}. {stp}")
                if c.get("what_if"):
                    st.markdown("**What-if skill gains:**")
                    wf_badges = [f"Learn {w['skill']} -> +{w['delta_pct']}% match" for w in c["what_if"]]
                    st.html(badges(wf_badges, "b-violet"))

            with d_t2:
                # Dynamic Beginner / Intermediate / Advanced gap breakdown
                gap_rich = rich_gap_details(
                    career_name, res["svec"], KG,
                    explicit_skills=res.get("explicit_skills", False),
                    n_rows=18,
                    completed_skills=all_completed,
                    prioritize_high_demand=high_demand_focus,
                )
                grouped = gap_rich["grouped"]
                for lvl in ("Beginner", "Intermediate", "Advanced"):
                    items = grouped.get(lvl, [])
                    st.markdown(f"#### {lvl} Skills ({len(items)})")
                    if not items:
                        st.caption(f"No pending {lvl.lower()} gaps for this role.")
                        continue
                    for g in items:
                        course_txt = "; ".join(f"{x['title']} ({x['provider']})" for x in g["courses"]) or "Information unavailable"
                        cert_txt = "; ".join(f"{x['title']} ({x['provider']})" for x in g["certifications"]) or "Information unavailable"
                        link_html = f'<a href="{esc(g["link"])}" target="_blank">{esc(g["link"])}</a>' if g["link"] != "Information unavailable" else "Information unavailable"
                        st.html(f"""
                        <div class="gap-card">
                          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
                            <b>{esc(g['skill'])}</b>
                            <div>
                              <span class="badge b-blue">{esc(g['level'])}</span>
                              <span class="badge b-amber">{esc(g['priority'])} priority</span>
                              <span class="badge b-slate">{esc(g['status'])}</span>
                            </div>
                          </div>
                          <div style="font-size:0.84rem;color:var(--muted);margin-top:4px;"><b>Why required:</b> {esc(g['why_required'])}</div>
                          <div style="font-size:0.84rem;margin-top:4px;"><b>Courses:</b> {esc(course_txt)} &middot; <b>Certifications:</b> {esc(cert_txt)}</div>
                          <div style="font-size:0.82rem;color:var(--muted);margin-top:3px;">
                            <b>Provider:</b> {esc(g['provider'])} &middot;
                            <b>Duration:</b> {esc(g['duration'])} &middot;
                            <b>Cost:</b> {esc(g['free_or_paid'])} &middot;
                            <b>Link:</b> {link_html}
                          </div>
                        </div>
                        """)

            with d_t3:
                live_gap_table = skill_gap_table(
                    career_name, res["svec"], KG,
                    explicit_skills=res.get("explicit_skills", False),
                    completed_skills=all_completed,
                    prioritize_high_demand=high_demand_focus,
                )
                live_roadmap = learning_roadmap(career_name, live_gap_table, hours_per_week)
                total_weeks = sum(ph.get("weeks", 2) for ph in live_roadmap)

                trackable = [row["Skill"] for row in live_gap_table if row["Status"] != "Possessed"]
                done_set_low = {s.lower() for s in all_completed}
                done_cnt = sum(1 for sk in trackable if sk.lower() in done_set_low)
                rem_cnt = max(0, len(trackable) - done_cnt)

                pm1, pm2, pm3 = st.columns(3)
                pm1.metric("Estimated timeline", f"About {total_weeks} weeks")
                pm2.metric("Completed skills", f"{done_cnt} of {len(trackable)}")
                pm3.metric("Remaining skills", rem_cnt)
                if trackable:
                    st.progress(done_cnt / len(trackable))

                st.markdown("**Mark completed skills (updates your match score & plan automatically):**")
                if trackable:
                    cb_cols = st.columns(3)
                    for ti, sk_name in enumerate(trackable):
                        is_done = sk_name.lower() in done_set_low
                        new_val = cb_cols[ti % 3].checkbox(
                            sk_name, value=is_done,
                            key=f"chk_{profile_id}_{career_name}_{sk_name}",
                        )
                        if new_val != is_done:
                            updated_all = set_skill_completed(profile_id, career_name, sk_name, new_val)
                            new_res = run_career_analysis(
                                prof, res["skills"], updated_all,
                                res.get("explicit_skills", True),
                                baseline_scores=res.get("baseline_scores"),
                            )
                            if new_res:
                                new_res["profile_id"] = profile_id
                                st.session_state["results"] = new_res
                            st.rerun()

                st.markdown("**Week-by-week learning timeline:**")
                for ph in live_roadmap:
                    st_cls = "b-green" if ph["status"] == "Completed" else ("b-amber" if ph["status"] == "In Progress" else "b-slate")
                    with st.expander(f"{ph['label']} ({ph['estimated_hours']} hrs) â€” {ph['goal']} [{ph['status']}]", expanded=(ph["phase"] == 1)):
                        if ph.get("completed_skills"):
                            st.markdown("**Completed:** " + ", ".join(f"`{s}`" for s in ph["completed_skills"]))
                        if ph.get("upcoming_skills"):
                            st.markdown("**Upcoming skills:** " + ", ".join(f"`{s}`" for s in ph["upcoming_skills"]))
                        if ph.get("resources"):
                            st.markdown("**Learning resources:** " + " Â· ".join(ph["resources"]))
                        st.markdown(f"**Mini project:** {ph['project']}")
                        st.markdown(f"**Milestone:** _{ph['milestone']}_")

            with d_t4:
                for e in c["evidence"][:3]:
                    meta = " Â· ".join(p for p in [esc(e.get("company_type", "")), esc(e.get("location", ""))] if p)
                    st.html(f"""
                    <div class="ev-card">
                      <div class="ev-title">{esc(e['title'])}</div>
                      <div class="ev-meta">{meta or 'India'} &middot; Skills: {esc(e.get('skills', 'Various'))}</div>
                      <div class="ev-body">{esc(e['description'][:240])}</div>
                    </div>
                    """)

            with d_t5:
                st.markdown(f"**Role-Specific Mock Interview for {career_name}**")
                qs = llm.generate_interview_questions(career_name, c["matched"], c["gap"])
                for qi, q_obj in enumerate(qs):
                    with st.expander(f"Q{qi + 1} [{q_obj['type']}]: {q_obj['skill']}", expanded=(qi == 0)):
                        st.markdown(q_obj["question"])
                        ans_txt = st.text_area("Your answer", key=f"iv_ans_{sel_idx}_{qi}", height=80, placeholder="Structure your answer: Context -> Action -> Result")
                        if st.button("Evaluate answer", key=f"iv_btn_{sel_idx}_{qi}"):
                            ev_res = llm.evaluate_interview_answer(
                                career_name, q_obj["skill"], q_obj["question"], ans_txt,
                                provider=_provider, api_key=_api_key,
                            )
                            st.metric("Answer Score", f"{ev_res['score']} / 100")
                            st.info(ev_res["feedback"])

            with d_t6:
                st.markdown(f"**Tailored ATS Resume Bullets for {career_name}**")
                st.caption("Copy these action-oriented bullets directly into your resume:")
                bullets = llm.generate_ats_bullets(career_name, prof, c["matched"], c["gap"], c["evidence"])
                for b in bullets:
                    st.markdown(f"- {b}")

        # Compare View
        with st.expander("Compare careers side-by-side", expanded=False):
            all_careers = [a["career"] for a in res["all"]]
            cmp_sel = st.multiselect(
                "Choose 2 or 3 careers to compare",
                all_careers,
                default=all_careers[:2],
                max_selections=3,
                key="cmp_careers_sel",
            )
            if len(cmp_sel) >= 2:
                cmp_rows = []
                radar_data = []
                for cname in cmp_sel:
                    ri = next((a for a in res["all"] if a["career"] == cname), {})
                    gt_c = skill_gap_table(cname, res["svec"], KG, explicit_skills=res.get("explicit_skills", False), completed_skills=all_completed)
                    rm_c = learning_roadmap(cname, gt_c, hours_per_week)
                    wks = sum(p.get("weeks", 2) for p in rm_c)
                    cmp_rows.append({
                        "Career": cname,
                        "Match %": round(ri.get("final_score", ri.get("match_score", 0)) * 100, 1),
                        "Skill match %": round(ri.get("content_score", 0) * 100, 1),
                        "Growth potential %": round(ri.get("graph_score", 0) * 100, 1),
                        "Market demand": demand_tier(ri.get("india_demand", 0)),
                        "Readiness %": round(ri.get("readiness", 0) * 100, 1),
                        "Est. weeks": wks,
                    })
                    radar_data.append({
                        "career": cname,
                        "skill_match": ri.get("content_score", 0.5),
                        "growth": ri.get("graph_score", 0.5),
                        "demand": ri.get("india_demand", 0.5),
                        "readiness": ri.get("readiness", 0.5),
                    })
                c_tbl, c_rad = st.columns([1.3, 1], gap="medium")
                with c_tbl:
                    st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)
                with c_rad:
                    st.html(svg_radar_chart(radar_data))
            else:
                st.info("Select at least 2 careers to compare.")

        # PDF Export
        st.download_button(
            "Download career report (PDF)",
            data=build_pdf(res),
            file_name=f"{prof.get('name', 'candidate')}_CareerAI_Report.pdf",
            mime="application/pdf",
        )

# â”€â”€â”€ CAREER COUNSELLOR TAB â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
with tab_chat:
    st.html("""
    <div class="step-header">
      <span class="step-badge">Q</span>
      <span class="step-heading">Career Counsellor</span>
    </div>
    """)
    res_chat = st.session_state.get("results")
    if not res_chat:
        st.info("Complete your profile in **Find My Career** first, then ask follow-up questions here.")
    else:
        top_career = res_chat["cards"][0]["rec"]["career"] if res_chat["cards"] else "your target career"
        chat_lang = st.radio(
            "Language",
            ["English", "à°¤à±†à°²à±à°—à± (Telugu)", "à¤¹à¤¿à¤¨à¥à¤¦à¥€ (Hindi)"],
            index=["English", "à°¤à±†à°²à±à°—à± (Telugu)", "à¤¹à¤¿à¤¨à¥à¤¦à¥€ (Hindi)"].index(resp_lang),
            horizontal=True,
            key="chat_lang_radio",
        )
        chat_hist = st.session_state.setdefault("chat_history", [])
        q_cols = st.columns(3)
        quick_q = None
        if "Telugu" in chat_lang:
            b1, b2, b3 = "à°®à±à°‚à°¦à±à°—à°¾ à°à°‚ à°¨à±‡à°°à±à°šà±à°•à±‹à°µà°¾à°²à°¿?", "à°‡à°‚à°¡à°¿à°¯à°¨à± à°œà°¾à°¬à±à°¸à± à°à°‚ à°…à°¡à±à°—à±à°¤à±à°¨à±à°¨à°¾à°¯à°¿?", "#1 vs #2 à°ªà±‹à°²à±à°šà°‚à°¡à°¿"
            ph_txt = "à°®à±€ à°•à±†à°°à±€à°°à±, à°¸à±à°•à°¿à°²à±à°¸à± à°²à±‡à°¦à°¾ à°•à±‹à°°à±à°¸à±à°² à°—à±à°°à°¿à°‚à°šà°¿ à°…à°¡à°—à°‚à°¡à°¿..."
        elif "Hindi" in chat_lang:
            b1, b2, b3 = "à¤ªà¤¹à¤²à¥‡ à¤•à¥à¤¯à¤¾ à¤¸à¥€à¤–à¥‡à¤‚?", "à¤­à¤¾à¤°à¤¤à¥€à¤¯ à¤¨à¥Œà¤•à¤°à¤¿à¤¯à¥‹à¤‚ à¤®à¥‡à¤‚ à¤•à¥à¤¯à¤¾ à¤®à¤¾à¤à¤— à¤¹à¥ˆ?", "#1 vs #2 à¤•à¥€ à¤¤à¥à¤²à¤¨à¤¾ à¤•à¤°à¥‡à¤‚"
            ph_txt = "à¤…à¤ªà¤¨à¥‡ à¤•à¤°à¤¿à¤¯à¤°, à¤¸à¥à¤•à¤¿à¤²à¥à¤¸ à¤¯à¤¾ à¤•à¥‹à¤°à¥à¤¸ à¤•à¥‡ à¤¬à¤¾à¤°à¥‡ à¤®à¥‡à¤‚ à¤ªà¥‚à¤›à¥‡à¤‚..."
        else:
            b1, b2, b3 = "What should I learn first?", "What do Indian jobs ask for?", "Compare #1 vs #2 match"
            ph_txt = "Ask about your recommended careers, skill gaps, or courses..."

        if q_cols[0].button(b1, key="qq_1"):
            quick_q = f"Which missing skills should I learn first for {top_career} and which courses do you recommend?"
        if q_cols[1].button(b2, key="qq_2"):
            quick_q = f"Based on Indian job listings, what skills and certifications matter most for {top_career}?"
        if q_cols[2].button(b3, key="qq_3"):
            c2_name = res_chat["cards"][1]["rec"]["career"] if len(res_chat["cards"]) > 1 else top_career
            quick_q = f"Should I target {top_career} or {c2_name} given my current skills?"

        for msg in chat_hist:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input(ph_txt)
        prompt_q = quick_q or user_q
        if prompt_q:
            chat_hist.append({"role": "user", "content": prompt_q})
            with st.chat_message("user"):
                st.markdown(prompt_q)
            with st.chat_message("assistant"):
                with st.spinner("Finding personalized career insights..."):
                    idx_chat = rag.get_index(backend=_backend)
                    ev_chat = idx_chat.search(f"{top_career} {prompt_q}", top_k=4)
                    reply, _ = llm.chat_response(
                        prompt_q, res_chat["profile"], res_chat["cards"], ev_chat,
                        provider=_provider, api_key=_api_key, language=chat_lang,
                    )
                    st.markdown(reply)
            chat_hist.append({"role": "assistant", "content": reply})

        if chat_hist and st.button("Clear conversation", key="clear_chat"):
            st.session_state["chat_history"] = []
            st.rerun()

# â”€â”€â”€ ABOUT CAREERAI TAB â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
with tab_about:
    st.html("""
    <div class="step-header">
      <span class="step-heading">How CareerAI Works</span>
    </div>
    """)
    for title, sub, desc in [
        ("1. Profile & Resume Analysis", "Resume upload or guided form",
         "Reads your academic details, projects, internships, certifications, and skills into one unified profile."),
        ("2. Career Matching", f"{stt['occupations']} IT Career Paths",
         "Matches your skills and interests against real Indian job market demand to rank your top 3 career fits."),
        ("3. Skill-Gap & Learning Plan", "Beginner, Intermediate & Advanced",
         "Maps missing skills to real courses and certifications and scales a week-by-week plan to your study hours."),
        ("4. Progress & Re-Ranking", "Persistent skill tracking",
         "Every skill you complete updates your match percentage and refreshes your learning plan automatically."),
    ]:
        st.html(f'<div class="pipe-step"><h4>{title}</h4><div class="pipe-mod">{sub}</div><p>{desc}</p></div>')

    # Friendly Accuracy Card (plain numbers only, no jargon)
    summary_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "summary.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as _sf:
                _sum = json.load(_sf)
            st.markdown("#### How accurate is CareerAI?")
            ac1, ac2, ac3 = st.columns(3)
            ac1.metric("Correct career in top 3", f"{_sum.get('top3_hit_pct', 0):.1f}%")
            ac2.metric("Correct career in top 5", f"{_sum.get('top5_hit_pct', 0):.1f}%")
            ac3.metric("Test profiles evaluated", f"{_sum.get('n_profiles', 300)}")
            st.caption("Measured by masking 30â€“50% of skills from real Indian job listings and checking whether CareerAI recovers the true career.")
        except Exception:
            pass

# â”€â”€â”€ FOOTER â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
st.html("""
<div class="app-footer">
  <b>CareerAI</b> &mdash; MGIT Department of Information Technology &middot; Batch IT-26-01 &middot; Recommendations are guidance, not guarantees.
</div>
""")



