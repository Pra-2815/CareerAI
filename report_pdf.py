"""
report_pdf.py - PDF report generator for CareerAI using ReportLab.

Public API:
  build_pdf(res: dict) -> bytes
"""

import io
import json
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch


def _clean_text(text: str) -> str:
    """Escape special XML characters for ReportLab Paragraphs and clean markdown bold."""
    if not text:
        return ""
    # Strip markdown bold/italic markers if any remain
    s = str(text)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Convert double asterisks to bold tags if appropriate
    # Simple converter for **bold** -> <b>bold</b>
    parts = s.split("**")
    if len(parts) > 1:
        res = []
        for i, part in enumerate(parts):
            if i % 2 == 1:
                res.append(f"<b>{part}</b>")
            else:
                res.append(part)
        s = "".join(res)
    return s


def build_pdf(res: dict) -> bytes:
    """Generate a clean, structured PDF report for the CareerAI recommendation result.

    Sections:
      1. Student profile summary (name, CGPA, experience, input skills)
      2. Top 3 careers with scores & methodology weights
      3. Matching and missing skills breakdown
      4. Skill-gap table (priority, status, recommended action)
      5. RAG job-market evidence with source labels (sample / imported)
      6. Learning roadmap (phased timeline & milestones)
      7. Limitations section (sample data, manual India demand estimate)
    """
    buffer = io.BytesIO()

    # Target standard margins
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    primary_color = colors.HexColor("#1a2f4e")
    accent_color = colors.HexColor("#1e5799")
    dark_gray = colors.HexColor("#2d3748")
    light_bg = colors.HexColor("#f8fafc")
    border_color = colors.HexColor("#e2e8f0")

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=primary_color,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748b"),
    )
    h1_style = ParagraphStyle(
        "Header1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "Header2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=accent_color,
        spaceBefore=6,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=dark_gray,
    )
    body_bold = ParagraphStyle(
        "BodyBold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=dark_gray,
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell_style,
        fontName="Helvetica-Bold",
    )
    limitation_style = ParagraphStyle(
        "LimitationText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#7c2d12"),
    )

    story = []

    # Title & Banner
    story.append(Paragraph("CareerAI — Career Recommendation Report", title_style))
    story.append(Paragraph("Explainable Recommendation Engine · Knowledge Graph · RAG · LLM Guidance", subtitle_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent_color, spaceBefore=2, spaceAfter=8))

    # 1. Student Profile Summary
    p = res.get("profile", {})
    p_name = p.get("name", "Student") or "Student"
    p_gpa = f"{p.get('gpa'):.1f}" if p.get("gpa") else "N/A"
    p_exp = f"{p.get('experience_years', 0)} yr(s)" if p.get("experience_years") is not None else "Fresher"
    skills_list = res.get("skills", [])
    skills_str = ", ".join(skills_list) if skills_list else "None listed"

    story.append(Paragraph("1. Student Profile Summary", h1_style))
    profile_data = [
        [Paragraph("<b>Candidate Name:</b>", body_style), Paragraph(_clean_text(p_name), body_style),
         Paragraph("<b>CGPA:</b>", body_style), Paragraph(_clean_text(p_gpa), body_style)],
        [Paragraph("<b>Experience:</b>", body_style), Paragraph(_clean_text(p_exp), body_style),
         Paragraph("<b>Identified Skills:</b>", body_style), Paragraph(_clean_text(skills_str), body_style)],
    ]
    t_prof = Table(profile_data, colWidths=[1.1 * inch, 2.2 * inch, 1.0 * inch, 3.1 * inch])
    t_prof.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), light_bg),
        ("BOX", (0, 0), (-1, -1), 0.5, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t_prof)
    story.append(Spacer(1, 8))

    # 2. Methodology & Scoring Weights
    story.append(Paragraph("2. Methodology & Recommendation Scoring", h1_style))
    alpha_val = float(res.get("alpha", 0.6))
    active_mode = res.get("mode")
    if not active_mode and res.get("cards"):
        active_mode = res["cards"][0].get("rec", {}).get("mode")
    if not active_mode:
        active_mode = "GCN + GMF (trained on synthetic data)"

    active_demand_source = res.get("demand_source", "sample postings")
    beta_val = res.get("beta", 0.5)
    mode_info = (f"<b>Engine Mode:</b> {_clean_text(active_mode)} &nbsp;|&nbsp; "
                 f"<b>Fusion Weight α (GCN):</b> {alpha_val:.2f} &nbsp;|&nbsp; "
                 f"<b>Demand Source:</b> {_clean_text(active_demand_source)} (β={beta_val:.1f})")
    story.append(Paragraph(mode_info, body_style))
    story.append(Spacer(1, 3))

    # Read models/metrics.json if present
    metrics_path = os.path.join(os.path.dirname(__file__), "models", "metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as _mf:
                mdata = json.load(_mf)
            gcn_m = mdata.get("gcn", {})
            gmf_m = mdata.get("gmf", {})
            fused_m = mdata.get("fused", {})
            ds_label = _clean_text(mdata.get("data_source", "REAL (Naukri India IT Postings)"))
            ds_note = _clean_text(mdata.get("warning", ""))
            metrics_summary = (
                f"<b>Offline Model Metrics (Data source: {ds_label}):</b><br/>"
                f"• GCN: Precision@3={gcn_m.get('precision@3', 0):.2%}, Recall@3={gcn_m.get('recall@3', 0):.2%}, NDCG@3={gcn_m.get('ndcg@3', 0):.2%}<br/>"
                f"• GMF: Precision@3={gmf_m.get('precision@3', 0):.2%}, Recall@3={gmf_m.get('recall@3', 0):.2%}, NDCG@3={gmf_m.get('ndcg@3', 0):.2%}<br/>"
                f"• Fused (α={mdata.get('alpha', alpha_val):.2f}): Precision@3={fused_m.get('precision@3', 0):.2%}, Recall@3={fused_m.get('recall@3', 0):.2%}, NDCG@3={fused_m.get('ndcg@3', 0):.2%}<br/>"
                + (f"<i>Note: {ds_note}</i>" if ds_note else "")
            )
            story.append(Paragraph(metrics_summary, body_style))
        except Exception:
            story.append(Paragraph("Trained-model metrics file could not be parsed.", body_style))
    else:
        story.append(Paragraph("No trained-model metrics are available.", body_style))
    story.append(Spacer(1, 4))

    # Top 3 Careers Table
    top_careers_data = [
        [Paragraph("<b>Rank</b>", table_cell_bold),
         Paragraph("<b>Career Path</b>", table_cell_bold),
         Paragraph("<b>Fused Match</b>", table_cell_bold),
         Paragraph("<b>GCN Score</b>", table_cell_bold),
         Paragraph("<b>GMF Score</b>", table_cell_bold),
         Paragraph("<b>India Demand</b>", table_cell_bold)]
    ]
    for c in res.get("cards", []):
        r = c.get("rec", {})
        top_careers_data.append([
            Paragraph(f"#{r.get('rank', '-')}", table_cell_style),
            Paragraph(f"<b>{_clean_text(r.get('career', ''))}</b>", table_cell_style),
            Paragraph(f"{r.get('final_score', r.get('match_score', 0)):.1%}", table_cell_style),
            Paragraph(f"{r.get('gcn_score', r.get('content_score', 0)):.1%}", table_cell_style),
            Paragraph(f"{r.get('gmf_score', r.get('graph_score', 0)):.1%}", table_cell_style),
            Paragraph(f"{r.get('india_demand', 0):.1%}", table_cell_style),
        ])
    t_top = Table(top_careers_data, colWidths=[0.6 * inch, 2.8 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch])
    t_top.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("BOX", (0, 0), (-1, -1), 0.5, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t_top)
    story.append(Spacer(1, 8))

    # Detailed breakdown per top career
    for c in res.get("cards", []):
        r = c.get("rec", {})
        c_title = f"Career Breakdown: #{r.get('rank', '-')} {r.get('career', '')}"
        career_elements = []

        career_elements.append(Paragraph(c_title, h1_style))
        career_elements.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceBefore=1, spaceAfter=4))

        # 3. Matching and Missing Skills
        matched_skills = [m.get("name", "") for m in c.get("matched", []) if m.get("name")]
        gap_skills = [g.get("name", "") for g in c.get("gap", []) if g.get("name")]
        matched_str = ", ".join(matched_skills[:12]) if matched_skills else "None identified"
        gap_str = ", ".join(gap_skills[:12]) if gap_skills else "None identified"

        skills_comp = [
            [Paragraph("<b>Matching Skills (Possessed):</b>", table_cell_bold),
             Paragraph(_clean_text(matched_str), table_cell_style)],
            [Paragraph("<b>Missing / Gap Skills:</b>", table_cell_bold),
             Paragraph(_clean_text(gap_str), table_cell_style)],
        ]
        t_skills = Table(skills_comp, colWidths=[2.2 * inch, 5.2 * inch])
        t_skills.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), light_bg),
            ("BOX", (0, 0), (-1, -1), 0.5, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        career_elements.append(t_skills)
        career_elements.append(Spacer(1, 4))

        # 4. Skill Gap Table
        gt = c.get("gap_table", [])
        if gt:
            career_elements.append(Paragraph("<b>Skill-Gap Table, Levels &amp; Recommended Courses</b>", h2_style))
            gt_data = [
                [Paragraph("<b>Skill / Tech</b>", table_cell_bold),
                 Paragraph("<b>Level</b>", table_cell_bold),
                 Paragraph("<b>Status</b>", table_cell_bold),
                 Paragraph("<b>Priority</b>", table_cell_bold),
                 Paragraph("<b>Course / Cert &amp; Action</b>", table_cell_bold)]
            ]
            for row in gt[:12]:
                pri = row.get("Priority", "Medium")
                pri_color = "#b91c1c" if pri == "High" else ("#b45309" if pri == "Medium" else "#4b5563")
                course_txt = row.get("Course / Certification", "")
                act_txt = row.get("Recommended action", "")
                combined_act = (f"<b>{_clean_text(course_txt)}</b><br/>{_clean_text(act_txt)}"
                                if course_txt else _clean_text(act_txt))
                gt_data.append([
                    Paragraph(f"<b>{_clean_text(row.get('Skill', ''))}</b>", table_cell_style),
                    Paragraph(_clean_text(row.get("Level", "Intermediate")), table_cell_style),
                    Paragraph(_clean_text(row.get("Status", "")), table_cell_style),
                    Paragraph(f"<font color='{pri_color}'><b>{_clean_text(pri)}</b></font>", table_cell_style),
                    Paragraph(combined_act, table_cell_style),
                ])
            t_gt = Table(gt_data, colWidths=[1.4 * inch, 0.8 * inch, 1.1 * inch, 0.65 * inch, 3.45 * inch])
            t_gt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            career_elements.append(t_gt)
            career_elements.append(Spacer(1, 4))

        # 5. RAG Job-Market Evidence
        ev_list = c.get("evidence", [])
        if ev_list:
            career_elements.append(Paragraph("<b>Job-Market Retrieval Evidence (RAG)</b>", h2_style))
            ev_data = [
                [Paragraph("<b>Posting Title & Details</b>", table_cell_bold),
                 Paragraph("<b>Source</b>", table_cell_bold),
                 Paragraph("<b>Required Skills in Posting</b>", table_cell_bold)]
            ]
            for ev in ev_list:
                src_label = str(ev.get("source", "sample")).upper()
                src_badge = f"<font color='#0284c7'><b>[{_clean_text(src_label)}]</b></font>"
                title_loc = f"<b>{_clean_text(ev.get('title', 'Role'))}</b> ({_clean_text(ev.get('company_type', 'Company'))}, {_clean_text(ev.get('location', 'India'))})"
                ev_data.append([
                    Paragraph(title_loc, table_cell_style),
                    Paragraph(src_badge, table_cell_style),
                    Paragraph(_clean_text(ev.get("skills", "")), table_cell_style),
                ])
            t_ev = Table(ev_data, colWidths=[2.8 * inch, 0.9 * inch, 3.7 * inch])
            t_ev.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            career_elements.append(t_ev)
            career_elements.append(Spacer(1, 4))

        # 6. Learning Roadmap
        roadmap = c.get("roadmap", [])
        if roadmap:
            career_elements.append(Paragraph("<b>Personalized Learning Roadmap</b>", h2_style))
            rm_data = [
                [Paragraph("<b>Phase & Timeline</b>", table_cell_bold),
                 Paragraph("<b>Focus Goal & Skills</b>", table_cell_bold),
                 Paragraph("<b>Hands-On Project & Milestone</b>", table_cell_bold)]
            ]
            for ph in roadmap:
                skills_str_ph = ", ".join(ph.get("core_skills", []))
                res_str_ph = "; ".join(ph.get("resources", [])[:2])
                focus_cell = f"<b>Goal:</b> {_clean_text(ph.get('goal', ''))}<br/><b>Skills:</b> {_clean_text(skills_str_ph)}"
                if res_str_ph:
                    focus_cell += f"<br/><b>Resources:</b> {_clean_text(res_str_ph)}"
                proj_cell = f"<b>Project:</b> {_clean_text(ph.get('project', ''))}<br/><b>Milestone:</b> {_clean_text(ph.get('milestone', ''))}"
                rm_data.append([
                    Paragraph(f"<b>Phase {ph.get('phase')}:</b><br/>{_clean_text(ph.get('label', ''))}", table_cell_style),
                    Paragraph(focus_cell, table_cell_style),
                    Paragraph(proj_cell, table_cell_style),
                ])
            t_rm = Table(rm_data, colWidths=[1.4 * inch, 3.0 * inch, 3.0 * inch])
            t_rm.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("BOX", (0, 0), (-1, -1), 0.5, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            career_elements.append(t_rm)
            career_elements.append(Spacer(1, 6))

        story.append(KeepTogether(career_elements[:3]))
        for elem in career_elements[3:]:
            story.append(elem)

    # 7. Limitations & Disclaimers Section
    story.append(Spacer(1, 6))
    lim_elements = [
        Paragraph("7. Project Limitations & Data Disclaimers", h1_style),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#f87171"), spaceBefore=1, spaceAfter=4),
        Paragraph(
            "<b>Important System Scope &amp; Data Notes:</b><br/>"
            "• <b>Real Job Postings Corpus (RAG):</b> Retrieval operates on real Indian IT job postings "
            "(Naukri India corpus in <code>data/job_postings.csv</code>) plus O*NET occupation descriptions indexed in ChromaDB (all-MiniLM-L6-v2).<br/>"
            "• <b>India Demand Reweighting:</b> Technology and occupation weights are computed from the "
            "India Tech Hiring Report 2026 (17,723 postings) and the Naukri IT corpus.<br/>"
            "• <b>Knowledge Graph Scope:</b> Combines standardized O*NET taxonomies with modern industry roles, "
            "technologies, and verified courses/certifications across 34 occupations.<br/>"
            "• <b>Neural Models:</b> GCN and GMF are trained on real Indian IT job-posting skill profiles (Naukri) "
            "and evaluated on a 15% held-out test split.",
            limitation_style,
        ),
    ]
    lim_box = Table([[lim_elements[0]], [lim_elements[1]], [lim_elements[2]]], colWidths=[7.4 * inch])
    lim_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#fca5a5")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(KeepTogether([lim_box]))

    doc.build(story)
    return buffer.getvalue()
