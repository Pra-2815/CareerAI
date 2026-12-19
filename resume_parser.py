"""
resume_parser.py - Student Profile Module.

1. extract_text(file)        PDF / DOCX / TXT  ->  raw text   (pdfplumber, python-docx)
2. parse_resume(text)        raw text -> {name, gpa, experience_years, skills[]}

Parsing is RULE-BASED and uses the Knowledge Graph vocabulary (technologies, skills and the
alias table), so it works offline, is deterministic, and never needs an API key.
"""

import io
import os
import re

from kg import _norm, get_kg

SKILL_LINE_HINT = re.compile(
    r"^\s*(?:[-*\u2022\u25cf\u25aa]\s*)?(?:technical\s+|key\s+|core\s+)?"
    r"(skills?|technologies|technology|tech\s*stack|languages?|programming(?:\s+languages)?|tools?|"
    r"frameworks?|databases?|platforms?|software|libraries)\b[^:\n]{0,30}[:\-\u2013]\s*(.+)$", re.I)


# ----------------------------------------------------------------------------- text extraction
def _read_bytes(file):
    """Accept a Streamlit UploadedFile, an open binary file, bytes, or a path."""
    if isinstance(file, (bytes, bytearray)):
        return bytes(file)
    if isinstance(file, str):
        with open(file, "rb") as f:
            return f.read()
    if hasattr(file, "getvalue"):
        return file.getvalue()
    data = file.read()
    try:
        file.seek(0)
    except Exception:
        pass
    return data


def extract_text(file, filename: str = "") -> str:
    """Return the resume text, or a string starting with 'ERROR' if it cannot be read."""
    name = (filename or getattr(file, "name", "") or (file if isinstance(file, str) else "")).lower()
    try:
        data = _read_bytes(file)
    except Exception as e:
        return f"ERROR reading file: {e}"

    try:
        if name.endswith(".pdf"):
            import pdfplumber
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                pages = [(p.extract_text() or "") for p in pdf.pages]
            text = "\n".join(pages).strip()
            if not text:
                return "ERROR: this PDF has no selectable text (scanned image?). Please use a text-based PDF or DOCX."
            return text
        if name.endswith(".docx"):
            from docx import Document
            doc = Document(io.BytesIO(data))
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            parts.append(cell.text.strip())
            text = "\n".join(parts).strip()
            return text or "ERROR: the DOCX file contains no text."
        if name.endswith(".txt"):
            return data.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"ERROR reading resume: {type(e).__name__}: {e}"
    return "ERROR: unsupported file type. Please upload a PDF, DOCX or TXT resume."


# ----------------------------------------------------------------------------- field extractors
def _extract_name(text: str) -> str:
    for line in text.splitlines()[:8]:
        l = line.strip()
        if not l or "@" in l or re.search(r"\d", l) or len(l) > 45:
            continue
        if re.search(r"resume|curriculum|vitae|profile|objective|summary|contact", l, re.I):
            continue
        words = l.replace(",", " ").split()
        if 1 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z.\-']+", w) for w in words):
            return l.title() if l.isupper() else l
    return "Student"


def _extract_gpa(text: str) -> float:
    m = re.search(r"(?:cgpa|gpa|cpi|c\.g\.p\.a)\s*[:\-\u2013=]?\s*(\d{1,2}(?:\.\d{1,2})?)", text, re.I)
    if m:
        v = float(m.group(1))
        if 0 < v <= 10:
            return round(v, 2)
    m = re.search(r"(\d{1,2}(?:\.\d{1,2})?)\s*/\s*10\b", text)
    if m:
        v = float(m.group(1))
        if 0 < v <= 10:
            return round(v, 2)
    return 0.0


def _extract_experience(text: str) -> float:
    best = 0.0
    for line in text.splitlines():
        if re.search(r"experience|worked|working|employment", line, re.I):
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", line, re.I):
                best = max(best, float(m.group(1)))
    return min(best, 40.0)


# ----------------------------------------------------------------------------- skill extraction
_PATTERN_CACHE = {}


def _scan_pattern():
    """One regex over the curated alias whitelist (see KnowledgeGraph.scan_aliases)."""
    if "p" in _PATTERN_CACHE:
        return _PATTERN_CACHE["p"]
    terms = get_kg().scan_aliases()
    ordered = sorted(terms, key=lambda t: (-len(t), t))     # "machine learning" before "learning"
    alt = "|".join(re.escape(t) for t in ordered)
    pat = re.compile(r"(?<![A-Za-z0-9+#.])(" + alt + r")(?![A-Za-z0-9+#])", re.I)
    _PATTERN_CACHE["p"] = pat
    return pat


def extract_skills(text: str):
    """Return the skill strings found in the resume (original spelling, de-duplicated)."""
    kg = get_kg()
    found, seen = [], set()

    def add(s):
        n = _norm(s)
        if n and n not in seen:
            seen.add(n)
            found.append(s.strip())

    # 1) explicit "Skills: a, b, c" style lines - lets us keep short names like C, R, Go
    for line in text.splitlines():
        m = SKILL_LINE_HINT.match(line)
        if m:
            for tok in re.split(r"[,;|/\u2022\u00b7]|\s{2,}|\s-\s", m.group(2)):
                tok = tok.strip(" .()")
                if 1 <= len(tok) <= 40:
                    r = kg.resolve_skills([tok])
                    if r["direct"] or r["concept"]:
                        add(tok)
    # 2) scan the whole text for unambiguous technology names
    for m in _scan_pattern().finditer(text):
        add(m.group(1))
    return found


def is_valid_resume(text: str) -> tuple[bool, str]:
    """
    Strictly validate resumes and reject research papers, assignments,
    exams, syllabi, lecture notes, and unrelated documents.
    Returns (is_valid, reason_message).
    """
    txt = (text or "").strip()
    if len(txt) < 80:
        return False, "The uploaded file does not contain enough resume content."

    low = txt.lower()

    # 1. Hard-reject research papers, templates, assignments, exams, and syllabi
    paper_markers = re.findall(
        r"\b(?:paper\s+title|co-?author(?:'s)?|author(?:'s)?\s+name|designation|"
        r"abstract\s*:+|keywords\s*:|acknowledg(?:e)?ments?|references\s*:|"
        r"ieee\s+format|journal|proceedings|methodology|proposed\s+(?:system|method|design)|"
        r"experimental\s+results?|literature\s+survey|related\s+work|conclusion\s*:|"
        r"issn|isbn|doi\s*:|vol\.?\s*\d+|issue\s*\d+)\b",
        low,
    )
    if len(paper_markers) >= 2:
        return (
            False,
            "This file appears to be a research paper or academic manuscript, not a resume. Please upload a valid resume (PDF, DOCX, or TXT).",
        )

    academic_markers = re.findall(
        r"\b(?:assignments?(?:\s*[-\u2013]?\s*(?:i|ii|iii|1|2|3))?|submission\s+date|"
        r"regulation\s*[:\-]?\s*[a-z0-9-]+|academic\s+year|class\s*&\s*semester|"
        r"(?:i|ii|iii|iv|v|vi|vii|viii)\s+sem\b|question\s+paper|max\.?\s*marks|"
        r"answer\s+any|part\s*[-\u2013]\s*[ab]\b|btl\b|co[1-6]\b|course\s+outcomes?|"
        r"syllabus|lecture\s+notes|course\s+objectives?|unit\s*[-\u2013:]?\s*(?:i|ii|iii|iv|v|1|2|3|4|5)\b|"
        r"module\s*[-\u2013:]?\s*\d+|text\s*books?|reference\s+books?|bibliography|"
        r"theorem\s+\d+|learning\s+objectives?|table\s+of\s{0,3}contents|"
        r"institute\s+of\s+technology|department\s+of|deratment\s+of|explain\s+about)\b",
        low,
    )

    # 2. Require real resume structure (not just an "Email:" label on a paper template)
    section_hits = len(re.findall(
        r"(?im)(?:^|\n)\s*(?:summary|career\s+objective|objective|experience|work\s+experience|"
        r"employment\s+history|projects?|education|academic\s+background|skills?|"
        r"technical\s+skills?|certifications?|internships?|achievements?)\s*(?::|\n|$)",
        low,
    ))
    has_real_email = bool(re.search(
        r"(?<!\bid\b)\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        txt,
    ))
    has_phone = bool(re.search(r"(?:\+?\d[\d\s\-()]{8,}\d)", txt))
    has_profile_url = bool(re.search(r"\b(?:github\.com|linkedin\.com)\b", low))
    has_placeholder = bool(re.search(r"<\s*first\s+name\s*>|1author|2co-?author", low))

    if has_placeholder:
        return (
            False,
            "This file is a document template, not a personal resume. Please upload a valid resume.",
        )

    if len(academic_markers) >= 2 and section_hits < 2:
        return (
            False,
            "This document appears to be lecture notes, a syllabus, or an assignment rather than a resume. Please upload a valid resume.",
        )

    resume_signals = section_hits + int(has_real_email) + int(has_phone) + int(has_profile_url)
    if resume_signals < 2:
        return (
            False,
            "Could not verify this file as a resume (missing standard resume sections or contact details).",
        )

    return True, ""

def parse_resume(text: str) -> dict:
    """Raw resume text -> student profile dict."""
    text = text or ""
    return {"name": _extract_name(text), "gpa": _extract_gpa(text),
            "experience_years": _extract_experience(text), "skills": extract_skills(text)}


if __name__ == "__main__":
    sample = """RAVI KUMAR
    ravi@example.com | +91 98765 43210
    B.Tech CSE, CGPA: 8.4
    Technical Skills: Python, C, SQL, Machine Learning, TensorFlow, Git
    Projects: Built a sentiment classifier using scikit-learn and pandas; deployed with Docker on AWS.
    Experience: 1 year as Data Science intern
    """
    print(parse_resume(sample))




