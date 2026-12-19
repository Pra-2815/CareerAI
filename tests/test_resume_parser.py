"""
tests/test_resume_parser.py
===========================
Pytest suite for resume_parser.py:
  - Text extraction from PDF, DOCX, and TXT
  - Skill extraction using KG alias and explicit skill lines
  - Resume parsing for student profile (name, gpa, experience, skills)
  - Edge cases (missing files, empty inputs, scanned files)
"""

import os
from pathlib import Path
import pytest

from resume_parser import extract_text, extract_skills, parse_resume

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"


def test_extract_text_pdf():
    """Verify that text can be extracted from sample_resume_ml.pdf."""
    pdf_path = SAMPLES_DIR / "sample_resume_ml.pdf"
    assert pdf_path.exists(), f"Sample file {pdf_path} not found"
    text = extract_text(str(pdf_path))
    assert not text.startswith("ERROR"), f"PDF extraction failed: {text}"
    assert "AARAV SHARMA" in text.upper()
    assert "PYTHON" in text.upper()


def test_extract_text_docx():
    """Verify that text can be extracted from sample_resume_web.docx."""
    docx_path = SAMPLES_DIR / "sample_resume_web.docx"
    assert docx_path.exists(), f"Sample file {docx_path} not found"
    text = extract_text(str(docx_path))
    assert not text.startswith("ERROR"), f"DOCX extraction failed: {text}"
    assert len(text) > 100


def test_extract_text_txt():
    """Verify text extraction from a plain text resume."""
    txt_path = SAMPLES_DIR / "sample_resume_ml.txt"
    if txt_path.exists():
        text = extract_text(str(txt_path))
        assert not text.startswith("ERROR")
        assert "AARAV SHARMA" in text.upper()


def test_extract_text_missing_file():
    """Verify appropriate error message on non-existent file."""
    text = extract_text("samples/non_existent_file_xyz.pdf")
    assert text.startswith("ERROR")


def test_extract_skills_from_sample():
    """Verify that extract_skills captures known technologies from a skills section."""
    sample_text = """
    Technical Skills: Python, SQL, Docker, React, Git, AWS
    Projects: Trained machine learning models with scikit-learn and pandas.
    """
    skills = extract_skills(sample_text)
    assert len(skills) >= 5
    skills_lower = [s.lower() for s in skills]
    for expected in ["python", "sql", "docker", "react", "git", "scikit-learn"]:
        assert expected in skills_lower, f"Expected {expected} in extracted skills: {skills}"


def test_parse_resume_full():
    """Verify parse_resume extracts name, gpa, experience, and skills."""
    sample_text = """
    RAVI KUMAR
    ravi.kumar@example.com | +91 98765 43210
    B.Tech in Computer Science, CGPA: 8.75
    Technical Skills: Python, Java, SQL, Machine Learning, TensorFlow, Git, Docker
    Projects: Built a sentiment classifier using scikit-learn and pandas; deployed with Docker on AWS.
    Experience: 2 years as a junior software engineer.
    """
    profile = parse_resume(sample_text)
    assert profile["name"].upper() == "RAVI KUMAR"
    assert profile["gpa"] is not None and 8.0 <= profile["gpa"] <= 9.0
    assert profile["experience_years"] == 2.0
    assert len(profile["skills"]) >= 5


def test_parse_resume_empty():
    """Verify graceful handling of empty or whitespace input."""
    profile = parse_resume("")
    assert profile["name"] == "Student"
    assert profile["gpa"] in (None, 0.0)
    assert profile["skills"] == []
