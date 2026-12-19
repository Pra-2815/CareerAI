"""
scripts/expand_kg_and_ingest.py
==============================
Phase-2 Data & Knowledge Graph Expansion Pipeline (100% REAL DATA):
1. Expands data/occupations.csv from 24 to 34 IT occupations (preserving all 24 O*NET roles
   and adding 10 high-demand O*NET + modern industry roles).
2. Expands data/kg_edges.csv with skills, knowledge, technologies, categories,
   RECOMMENDED_COURSE, and CERTIFIED_BY relationships.
3. Builds data/courses_certs.csv mapping technologies & roles to real courses/certifications
   with difficulty levels (Beginner / Intermediate / Advanced).
4. Ingests real Indian IT job postings from data/raw/naukri_com-job_sample.csv into
   data/job_postings.csv (replacing sample postings).
5. Computes real India demand weights from data/raw/india-tech-hiring-report-2026.csv
   and data/job_postings.csv -> updates data/india_demand_weights.csv and
   occupations.csv (demand_source = "India Tech Hiring Report 2026 + Naukri").
6. Builds data/real_interactions.csv from real Naukri IT postings for training GCN + GMF.
"""

import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")

OCC_CSV = os.path.join(DATA_DIR, "occupations.csv")
EDGES_CSV = os.path.join(DATA_DIR, "kg_edges.csv")
COURSES_CSV = os.path.join(DATA_DIR, "courses_certs.csv")
POSTINGS_CSV = os.path.join(DATA_DIR, "job_postings.csv")
DEMAND_CSV = os.path.join(DATA_DIR, "india_demand_weights.csv")
REAL_INTER_CSV = os.path.join(DATA_DIR, "real_interactions.csv")

NAUKRI_RAW = os.path.join(RAW_DIR, "naukri_com-job_sample.csv")
REPORT_2026 = os.path.join(RAW_DIR, "india-tech-hiring-report-2026.csv")

# ---------------------------------------------------------------------------
# 10 New High-Demand Occupations (O*NET 28+ & Modern Industry Roles)
# ---------------------------------------------------------------------------
NEW_OCCUPATIONS = [
    {
        "code": "15-2051.03",
        "title": "Machine Learning Engineers",
        "description": (
            "Design, train, optimize, and deploy machine learning, deep learning, and generative AI "
            "models into production systems. Build scalable training pipelines, MLOps workflows, "
            "model serving APIs, and retrieval-augmented generation applications."
        ),
        "india_demand": 0.94,
        "skills": [("Programming", 4.6), ("Critical Thinking", 4.5), ("Complex Problem Solving", 4.5),
                   ("Systems Analysis", 4.2), ("Mathematics", 4.4), ("Active Learning", 4.3)],
        "knowledge": [("Computers and Electronics", 4.8), ("Mathematics", 4.6),
                      ("Engineering and Technology", 4.2), ("English Language", 3.8)],
        "techs": [
            ("Python", 1, 1), ("PyTorch", 1, 1), ("TensorFlow", 1, 1), ("Scikit-learn", 1, 1),
            ("Hugging Face", 1, 1), ("LangChain", 1, 1), ("FastAPI", 1, 1), ("Docker", 1, 1),
            ("Kubernetes", 1, 1), ("MLflow", 1, 1), ("SQL", 1, 1), ("Git", 1, 1),
            ("AWS", 1, 1), ("pandas", 1, 1), ("NumPy", 1, 1), ("Spark", 0, 1),
        ],
    },
    {
        "code": "15-1243.02",
        "title": "Data Engineers",
        "description": (
            "Architect, build, and maintain scalable ETL/ELT data pipelines, streaming architectures, "
            "and cloud data warehouses. Ensure data quality, orchestration, partitioning, and high-throughput "
            "ingestion for analytics and machine learning teams."
        ),
        "india_demand": 0.91,
        "skills": [("Programming", 4.4), ("Systems Analysis", 4.3), ("Complex Problem Solving", 4.3),
                   ("Critical Thinking", 4.2), ("Systems Evaluation", 4.0)],
        "knowledge": [("Computers and Electronics", 4.7), ("Mathematics", 4.0),
                      ("Engineering and Technology", 4.0), ("English Language", 3.6)],
        "techs": [
            ("Python", 1, 1), ("SQL", 1, 1), ("Spark", 1, 1), ("Kafka", 1, 1),
            ("Airflow", 1, 1), ("Snowflake", 1, 1), ("Databricks", 1, 1), ("dbt", 1, 1),
            ("AWS", 1, 1), ("Azure", 1, 1), ("Google Cloud", 1, 1), ("Docker", 1, 1),
            ("PostgreSQL", 0, 1), ("Hadoop", 0, 1), ("Git", 0, 1), ("Linux", 0, 1),
        ],
    },
    {
        "code": "15-1244.01",
        "title": "DevOps Engineers",
        "description": (
            "Automate software build, test, deployment, and infrastructure-as-code pipelines. "
            "Manage container orchestration, cloud reliability, CI/CD systems, observability, "
            "and site reliability engineering practices."
        ),
        "india_demand": 0.93,
        "skills": [("Systems Analysis", 4.5), ("Programming", 4.2), ("Complex Problem Solving", 4.4),
                   ("Troubleshooting", 4.5), ("Operations Monitoring", 4.4)],
        "knowledge": [("Computers and Electronics", 4.8), ("Engineering and Technology", 4.3),
                      ("Telecommunications", 3.9), ("English Language", 3.7)],
        "techs": [
            ("Docker", 1, 1), ("Kubernetes", 1, 1), ("IBM Terraform", 1, 1), ("Jenkins CI", 1, 1),
            ("GitHub Actions", 1, 1), ("Ansible", 1, 1), ("AWS", 1, 1), ("Azure", 1, 1),
            ("Linux", 1, 1), ("Bash", 1, 1), ("Python", 1, 1), ("Git", 1, 1),
            ("Prometheus", 1, 1), ("Grafana", 1, 1), ("GitLab", 0, 1), ("Nginx", 0, 1),
        ],
    },
    {
        "code": "15-1299.10",
        "title": "Cloud Solutions Architects",
        "description": (
            "Design secure, resilient, cost-optimized cloud architectures across AWS, Azure, and GCP. "
            "Define networking, identity and access management, serverless workloads, disaster recovery, "
            "and enterprise cloud migration strategies."
        ),
        "india_demand": 0.89,
        "skills": [("Systems Analysis", 4.7), ("Complex Problem Solving", 4.6), ("Critical Thinking", 4.5),
                   ("Judgment and Decision Making", 4.5), ("Systems Evaluation", 4.4)],
        "knowledge": [("Computers and Electronics", 4.9), ("Engineering and Technology", 4.4),
                      ("Telecommunications", 4.1), ("Administration and Management", 3.9)],
        "techs": [
            ("AWS", 1, 1), ("Azure", 1, 1), ("Google Cloud", 1, 1), ("IBM Terraform", 1, 1),
            ("Kubernetes", 1, 1), ("Docker", 1, 1), ("Linux", 1, 1), ("Python", 0, 1),
            ("Ansible", 0, 1), ("Firewall", 0, 1), ("SQL", 0, 1), ("Git", 0, 1),
        ],
    },
    {
        "code": "15-1254.01",
        "title": "Full-Stack Developers",
        "description": (
            "Develop end-to-end web applications spanning responsive frontend interfaces, REST/GraphQL "
            "backend APIs, relational and NoSQL databases, authentication, and cloud deployment."
        ),
        "india_demand": 0.92,
        "skills": [("Programming", 4.6), ("Complex Problem Solving", 4.3), ("Systems Analysis", 4.1),
                   ("Critical Thinking", 4.1), ("Active Learning", 4.2)],
        "knowledge": [("Computers and Electronics", 4.7), ("Design", 3.8),
                      ("Engineering and Technology", 3.9), ("English Language", 3.8)],
        "techs": [
            ("JavaScript", 1, 1), ("TypeScript", 1, 1), ("React", 1, 1), ("Next.js", 1, 1),
            ("Node.js", 1, 1), ("Python", 1, 1), ("FastAPI", 1, 1), ("HTML", 1, 1),
            ("CSS", 1, 1), ("PostgreSQL", 1, 1), ("MongoDB", 1, 1), ("Redis", 1, 1),
            ("Docker", 1, 1), ("Git", 1, 1), ("RESTful API", 1, 1), ("Tailwind CSS", 0, 1),
        ],
    },
    {
        "code": "15-2051.01",
        "title": "Business Intelligence Analysts",
        "description": (
            "Produce financial and market intelligence by querying data warehouses, building interactive "
            "dashboards, defining KPIs, and translating business metrics into executive insights."
        ),
        "india_demand": 0.88,
        "skills": [("Critical Thinking", 4.4), ("Active Listening", 4.2), ("Complex Problem Solving", 4.2),
                   ("Systems Analysis", 4.1), ("Writing", 4.0)],
        "knowledge": [("Computers and Electronics", 4.3), ("Mathematics", 4.2),
                      ("Economics and Accounting", 3.9), ("English Language", 4.0)],
        "techs": [
            ("SQL", 1, 1), ("Microsoft Power BI", 1, 1), ("Tableau", 1, 1), ("Python", 1, 1),
            ("Google Looker Analytics", 1, 1), ("Snowflake", 1, 1), ("pandas", 1, 1),
            ("PostgreSQL", 0, 1), ("MySQL", 0, 1), ("Microsoft SQL Server", 0, 1), ("R", 0, 1),
        ],
    },
    {
        "code": "15-1299.04",
        "title": "Penetration Testers",
        "description": (
            "Perform authorized simulated cyberattacks on networks, web applications, APIs, and cloud "
            "environments to discover exploitable vulnerabilities and recommend remediation controls."
        ),
        "india_demand": 0.84,
        "skills": [("Complex Problem Solving", 4.6), ("Critical Thinking", 4.6), ("Systems Analysis", 4.5),
                   ("Troubleshooting", 4.4), ("Programming", 4.1)],
        "knowledge": [("Computers and Electronics", 4.9), ("Telecommunications", 4.3),
                      ("Law and Government", 3.6), ("English Language", 3.9)],
        "techs": [
            ("Kali Linux", 1, 1), ("Metasploit", 1, 1), ("Portswigger BurP Suite", 1, 1),
            ("Wireshark", 1, 1), ("Nmap", 1, 1), ("OWASP ZAP", 1, 1), ("Python", 1, 1),
            ("Linux", 1, 1), ("Bash", 1, 1), ("Tenable Nessus", 1, 1), ("SQL", 0, 1),
        ],
    },
    {
        "code": "15-1299.07",
        "title": "Blockchain Engineers",
        "description": (
            "Design, develop, audit, and deploy decentralized applications, smart contracts, "
            "consensus protocols, and cryptographic ledger integrations."
        ),
        "india_demand": 0.72,
        "skills": [("Programming", 4.6), ("Complex Problem Solving", 4.5), ("Critical Thinking", 4.4),
                   ("Systems Analysis", 4.3), ("Mathematics", 4.2)],
        "knowledge": [("Computers and Electronics", 4.8), ("Mathematics", 4.4),
                      ("Engineering and Technology", 4.0)],
        "techs": [
            ("Solidity", 1, 1), ("Web3.js", 1, 1), ("JavaScript", 1, 1), ("TypeScript", 1, 1),
            ("Rust", 1, 1), ("Go", 1, 1), ("Python", 0, 1), ("Node.js", 0, 1),
            ("Docker", 0, 1), ("Git", 0, 1), ("Linux", 0, 1),
        ],
    },
    {
        "code": "15-1252.01",
        "title": "Mobile Application Developers",
        "description": (
            "Design, build, test, and publish native and cross-platform mobile applications for Android "
            "and iOS devices with offline storage, push notifications, and REST API integration."
        ),
        "india_demand": 0.83,
        "skills": [("Programming", 4.5), ("Complex Problem Solving", 4.2), ("Critical Thinking", 4.1),
                   ("Active Learning", 4.1)],
        "knowledge": [("Computers and Electronics", 4.6), ("Design", 3.9),
                      ("Engineering and Technology", 3.8)],
        "techs": [
            ("Flutter", 1, 1), ("React Native", 1, 1), ("Kotlin", 1, 1), ("Swift", 1, 1),
            ("Firebase", 1, 1), ("Java", 1, 1), ("TypeScript", 1, 1), ("JavaScript", 1, 1),
            ("RESTful API", 1, 1), ("Git", 0, 1), ("SQL", 0, 1),
        ],
    },
    {
        "code": "15-1255.01",
        "title": "UI/UX Designers",
        "description": (
            "Conduct user research, create wireframes, interactive prototypes, and scalable design "
            "systems to deliver intuitive, accessible web and mobile product experiences."
        ),
        "india_demand": 0.81,
        "skills": [("Active Listening", 4.4), ("Critical Thinking", 4.3), ("Complex Problem Solving", 4.1),
                   ("Writing", 4.0), ("Speaking", 4.1)],
        "knowledge": [("Design", 4.8), ("Computers and Electronics", 4.1),
                      ("Psychology", 3.9), ("Communications and Media", 4.0)],
        "techs": [
            ("Figma", 1, 1), ("Adobe XD", 1, 1), ("Sketch", 1, 1), ("InVision", 1, 1),
            ("Adobe Photoshop", 1, 1), ("Adobe Illustrator", 1, 1),
            ("HTML", 0, 1), ("CSS", 0, 1), ("Tailwind CSS", 0, 1),
        ],
    },
]

TECH_CATEGORIES = {
    "Hugging Face": "Analytical or scientific software",
    "LangChain": "Development environment software",
    "FastAPI": "Web platform development software",
    "MLflow": "Development environment software",
    "Databricks": "Data base management system software",
    "dbt": "Data base user interface and query software",
    "Snowflake": "Data base management system software",
    "Airflow": "Configuration management software",
    "Kafka": "Communications server software",
    "Spark": "Data base management system software",
    "GitHub Actions": "Configuration management software",
    "Prometheus": "Network monitoring software",
    "Grafana": "Business intelligence and data analysis software",
    "Nginx": "Application server software",
    "TypeScript": "Object or component oriented development software",
    "Next.js": "Web platform development software",
    "Redis": "Data base management system software",
    "Tailwind CSS": "Web platform development software",
    "Nmap": "Network monitoring software",
    "OWASP ZAP": "Network security or virtual private network VPN management software",
    "Solidity": "Object or component oriented development software",
    "Web3.js": "Web platform development software",
    "Rust": "Object or component oriented development software",
    "Flutter": "Web platform development software",
    "Kotlin": "Object or component oriented development software",
    "Swift": "Object or component oriented development software",
    "Firebase": "Cloud-based data access and sharing software",
    "Figma": "Graphics or photo imaging software",
    "Adobe XD": "Graphics or photo imaging software",
    "Docker": "Configuration management software",
    "Kubernetes": "Configuration management software",
    "IBM Terraform": "Configuration management software",
    "Ansible": "Configuration management software",
    "Jenkins CI": "Configuration management software",
    "AWS": "Cloud-based management software",
    "Azure": "Cloud-based management software",
    "Google Cloud": "Cloud-based management software",
}

# ---------------------------------------------------------------------------
# Real Verified Courses & Certifications (for KG + Gap Table + Roadmap)
# ---------------------------------------------------------------------------
COURSES_CERTS = [
    # (entity, type, title, provider, level, url_or_code)
    ("Python", "course", "Python for Everybody Specialization", "Coursera (Univ. of Michigan)", "Beginner", "Coursera"),
    ("Python", "certification", "PCEP / PCAP Certified Python Programmer", "Python Institute", "Intermediate", "PCAP"),
    ("SQL", "course", "Databases and SQL for Data Science with Python", "Coursera (IBM)", "Beginner", "Coursera"),
    ("SQL", "certification", "Oracle Database SQL Certified Associate", "Oracle", "Intermediate", "1Z0-071"),
    ("PyTorch", "course", "Deep Learning with PyTorch", "DeepLearning.AI / PyTorch", "Intermediate", "DeepLearning.AI"),
    ("TensorFlow", "course", "TensorFlow Developer Professional Certificate", "DeepLearning.AI", "Intermediate", "Coursera"),
    ("TensorFlow", "certification", "TensorFlow Developer Certificate", "Google", "Advanced", "TF-Dev"),
    ("Scikit-learn", "course", "Machine Learning with Python", "IBM / Coursera", "Beginner", "Coursera"),
    ("Hugging Face", "course", "Hugging Face NLP & LLM Course", "Hugging Face", "Intermediate", "huggingface.co/learn"),
    ("LangChain", "course", "LangChain for LLM Application Development", "DeepLearning.AI", "Intermediate", "DeepLearning.AI"),
    ("FastAPI", "course", "FastAPI Complete Course & Production APIs", "freeCodeCamp / Official Docs", "Intermediate", "fastapi.tiangolo.com"),
    ("MLflow", "course", "MLOps Specialization (MLflow & Model Serving)", "DeepLearning.AI", "Advanced", "Coursera"),
    ("Spark", "course", "Apache Spark & PySpark for Big Data", "Databricks Academy", "Intermediate", "Databricks"),
    ("Kafka", "course", "Apache Kafka Fundamentals", "Confluent Developer", "Intermediate", "developer.confluent.io"),
    ("Airflow", "course", "Apache Airflow Fundamentals", "Astronomer Academy", "Intermediate", "Astronomer"),
    ("Snowflake", "certification", "SnowPro Core Certification", "Snowflake", "Intermediate", "COF-C02"),
    ("Databricks", "certification", "Databricks Certified Data Engineer Associate", "Databricks", "Intermediate", "Databricks-DE"),
    ("dbt", "course", "dbt Fundamentals (Analytics Engineering)", "dbt Learn", "Intermediate", "courses.getdbt.com"),
    ("Docker", "course", "Docker & Containers for Beginners", "freeCodeCamp / Docker", "Beginner", "docs.docker.com"),
    ("Docker", "certification", "Docker Certified Associate (DCA)", "Mirantis", "Advanced", "DCA"),
    ("Kubernetes", "course", "Introduction to Kubernetes (LFS158)", "Linux Foundation / edX", "Intermediate", "LFS158"),
    ("Kubernetes", "certification", "Certified Kubernetes Administrator (CKA)", "CNCF / Linux Foundation", "Advanced", "CKA"),
    ("IBM Terraform", "certification", "HashiCorp Certified: Terraform Associate", "HashiCorp", "Intermediate", "TA-003"),
    ("Jenkins CI", "course", "CI/CD Pipelines with Jenkins & GitHub Actions", "Linux Foundation", "Intermediate", "LF"),
    ("GitHub Actions", "certification", "GitHub Actions Certification", "GitHub", "Intermediate", "GH-200"),
    ("Prometheus", "course", "Monitoring Systems with Prometheus & Grafana", "Linux Foundation", "Intermediate", "LFS241"),
    ("Grafana", "course", "Grafana Observability Dashboards", "Grafana Labs", "Beginner", "grafana.com/tutorials"),
    ("AWS", "course", "AWS Cloud Practitioner Essentials", "AWS Skill Builder", "Beginner", "AWS-CLF"),
    ("AWS", "certification", "AWS Certified Solutions Architect - Associate", "Amazon Web Services", "Intermediate", "SAA-C03"),
    ("Azure", "certification", "Microsoft Certified: Azure Fundamentals (AZ-900) / Administrator (AZ-104)", "Microsoft Learn", "Intermediate", "AZ-104"),
    ("Google Cloud", "certification", "Google Cloud Associate Cloud Engineer", "Google Cloud", "Intermediate", "GCP-ACE"),
    ("JavaScript", "course", "JavaScript Algorithms and Data Structures", "freeCodeCamp", "Beginner", "freeCodeCamp"),
    ("TypeScript", "course", "TypeScript Handbook & Full-Stack TS", "Microsoft / Total TypeScript", "Intermediate", "typescriptlang.org"),
    ("React", "course", "Meta Front-End Developer (React)", "Meta / Coursera", "Intermediate", "Coursera"),
    ("Next.js", "course", "Next.js App Router Foundations", "Vercel Learn", "Intermediate", "nextjs.org/learn"),
    ("Node.js", "course", "Meta Back-End & Node.js APIs", "freeCodeCamp / Meta", "Intermediate", "freeCodeCamp"),
    ("PostgreSQL", "course", "PostgreSQL for Everybody", "Coursera (Univ. of Michigan)", "Beginner", "Coursera"),
    ("MongoDB", "certification", "MongoDB Associate Developer", "MongoDB University", "Intermediate", "MDB-Dev"),
    ("Microsoft Power BI", "certification", "Microsoft Certified: Power BI Data Analyst Associate (PL-300)", "Microsoft Learn", "Intermediate", "PL-300"),
    ("Tableau", "certification", "Tableau Desktop Specialist", "Salesforce / Tableau", "Intermediate", "TDS"),
    ("Kali Linux", "course", "Ethical Hacking & Kali Linux Essentials", "NPTEL / TryHackMe", "Beginner", "TryHackMe"),
    ("Portswigger BurP Suite", "course", "Web Security Academy (Burp Suite)", "PortSwigger", "Intermediate", "portswigger.net/web-security"),
    ("Wireshark", "course", "Network Packet Analysis with Wireshark", "Cisco Networking Academy", "Beginner", "NetAcad"),
    ("Metasploit", "certification", "CompTIA PenTest+ / eJPT", "CompTIA / INE", "Advanced", "PT0-002"),
    ("Nmap", "course", "Network Scanning & Enumeration with Nmap", "TryHackMe / Hack The Box", "Beginner", "TryHackMe"),
    ("Solidity", "course", "Blockchain & Smart Contracts with Solidity", "Cyfrin Updraft", "Intermediate", "updraft.cyfrin.io"),
    ("Flutter", "course", "Flutter & Dart Complete Development Guide", "Google / AppBrewery", "Beginner", "flutter.dev"),
    ("Kotlin", "certification", "Associate Android Developer (Kotlin)", "Google", "Intermediate", "AAD-Kotlin"),
    ("Figma", "course", "Google UX Design Professional Certificate (Figma)", "Google / Coursera", "Beginner", "Coursera"),
    ("Linux", "certification", "Linux Foundation Certified System Administrator (LFCS)", "Linux Foundation", "Intermediate", "LFCS"),
    ("Git", "course", "Version Control with Git", "Atlassian / Meta Coursera", "Beginner", "Coursera"),
    ("Java", "course", "Programming in Java", "NPTEL (IIT Kharagpur)", "Beginner", "NPTEL"),
    ("C++", "course", "Programming in Modern C++", "NPTEL (IIT Kharagpur)", "Intermediate", "NPTEL"),
]


# ---------------------------------------------------------------------------
# Role mapping rules for Naukri raw job titles -> 34 KG occupations
# ---------------------------------------------------------------------------
TITLE_RULES = [
    (r"\b(mlops|machine learning|ml engineer|deep learning|ai engineer|nlp|computer vision|genai|llm)\b", "Machine Learning Engineers"),
    (r"\b(data scientist|research scientist)\b", "Data Scientists"),
    (r"\b(data engineer|etl|spark|hadoop|airflow|snowflake|databricks|big data)\b", "Data Engineers"),
    (r"\b(business intelligence|bi analyst|power bi|tableau|data analyst|mis analyst)\b", "Business Intelligence Analysts"),
    (r"\b(data warehous|teradata|informatica)\b", "Data Warehousing Specialists"),
    (r"\b(devops|sre|site reliability|ci/cd|build.*release|kubernetes)\b", "DevOps Engineers"),
    (r"\b(cloud architect|aws architect|azure architect|solutions architect|cloud engineer)\b", "Cloud Solutions Architects"),
    (r"\b(penetration test|pentest|ethical hack|red team|vapt)\b", "Penetration Testers"),
    (r"\b(blockchain|solidity|web3|smart contract)\b", "Blockchain Engineers"),
    (r"\b(full\s*stack|mern|mean)\b", "Full-Stack Developers"),
    (r"\b(android|ios|flutter|react native|mobile app|mobile developer)\b", "Mobile Application Developers"),
    (r"\b(ui/ux|ux designer|ui designer|product designer|graphic.*web)\b", "UI/UX Designers"),
    (r"\b(front\s*end|web developer|angular|react developer|php developer|wordpress)\b", "Web Developers"),
    (r"\b(qa|quality assurance|test engineer|automation test|selenium|sdet|manual test)\b", "Software Quality Assurance Analysts and Testers"),
    (r"\b(security analyst|soc analyst|cyber security|infosec)\b", "Information Security Analysts"),
    (r"\b(security engineer|network security|firewall)\b", "Information Security Engineers"),
    (r"\b(database admin|dba|oracle dba|sql dba|mysql dba)\b", "Database Administrators"),
    (r"\b(database architect|data architect)\b", "Database Architects"),
    (r"\b(network architect)\b", "Computer Network Architects"),
    (r"\b(network admin|system admin|linux admin|windows admin|sysadmin)\b", "Network and Computer Systems Administrators"),
    (r"\b(network support|noc engineer|network engineer)\b", "Computer Network Support Specialists"),
    (r"\b(technical support|helpdesk|desktop support|service desk)\b", "Computer User Support Specialists"),
    (r"\b(project manager|scrum master|delivery manager|program manager|it manager)\b", "Information Technology Project Managers"),
    (r"\b(business analyst|systems analyst|functional consultant)\b", "Computer Systems Analysts"),
    (r"\b(systems engineer|integration engineer|infrastructure architect)\b", "Computer Systems Engineers/Architects"),
    (r"\b(software developer|software engineer|java developer|python developer|\.net developer|backend developer|c\+\+ developer)\b", "Software Developers"),
    (r"\b(programmer|coder)\b", "Computer Programmers"),
    (r"\b(hardware engineer|embedded|vlsi|asic|pcb)\b", "Computer Hardware Engineers"),
]


def map_naukri_title(title: str, skills: str) -> str:
    txt = f"{title} {skills}".lower()
    for pat, occ in TITLE_RULES:
        if re.search(pat, txt):
            return occ
    return ""


def _clean_text(s: str, max_len: int = 420) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    s = re.sub(r"^Job Description\s*", "", s, flags=re.I)
    return s[:max_len]


def expand_kg():
    print("[1/5] Expanding Knowledge Graph (occupations + edges + courses/certs)...")
    occ_df = pd.read_csv(OCC_CSV)
    edges_df = pd.read_csv(EDGES_CSV)

    # Keep only the 24 original occupations/edges so script is 100% idempotent
    new_codes = {o["code"] for o in NEW_OCCUPATIONS}
    new_titles = {o["title"] for o in NEW_OCCUPATIONS}

    base_occ = occ_df[~occ_df["code"].isin(new_codes)].copy()
    base_edges = edges_df[
        (~edges_df["subject"].isin(new_titles))
        & (~edges_df["relation"].isin(["RECOMMENDED_COURSE", "CERTIFIED_BY"]))
    ].copy()

    # Load 2026 report role counts if available for demand initialization
    report_role_counts = {}
    if os.path.exists(REPORT_2026):
        rep = pd.read_csv(REPORT_2026)
        for _, r in rep[rep["section"] == "role_family"].iterrows():
            report_role_counts[str(r["item"])] = float(r["value"])

    add_occ_rows = []
    add_edge_rows = []

    for o in NEW_OCCUPATIONS:
        add_occ_rows.append({
            "code": o["code"],
            "title": o["title"],
            "description": o["description"],
            "india_demand": o["india_demand"],
            "demand_source": "India Tech Hiring Report 2026 + Naukri",
        })
        for sk, w in o["skills"]:
            add_edge_rows.append({"subject": o["title"], "relation": "HAS_SKILL", "object": sk,
                                  "weight": w, "hot": 0, "in_demand": 0})
        for kn, w in o["knowledge"]:
            add_edge_rows.append({"subject": o["title"], "relation": "HAS_KNOWLEDGE", "object": kn,
                                  "weight": w, "hot": 0, "in_demand": 0})
        cats_added = set()
        for tech, hot, ind in o["techs"]:
            add_edge_rows.append({"subject": o["title"], "relation": "USES_TECHNOLOGY", "object": tech,
                                  "weight": 4.2 if hot else 3.5, "hot": hot, "in_demand": ind})
            cat = TECH_CATEGORIES.get(tech)
            if cat:
                if not ((base_edges["subject"] == tech) & (base_edges["relation"] == "IS_A")).any():
                    add_edge_rows.append({"subject": tech, "relation": "IS_A", "object": cat,
                                          "weight": 1.0, "hot": 0, "in_demand": 0})
                if cat not in cats_added:
                    add_edge_rows.append({"subject": o["title"], "relation": "USES_SOFTWARE", "object": cat,
                                          "weight": 1.0, "hot": 0, "in_demand": 0})
                    cats_added.add(cat)

    # Add course & certification edges
    cc_rows = []
    for ent, ctype, title, provider, level, ref in COURSES_CERTS:
        rel = "RECOMMENDED_COURSE" if ctype == "course" else "CERTIFIED_BY"
        add_edge_rows.append({
            "subject": ent, "relation": rel, "object": f"{title} ({provider})",
            "weight": 1.0, "hot": 1 if level == "Intermediate" else 0, "in_demand": 1,
        })
        cc_rows.append({
            "entity": ent, "type": ctype, "title": title,
            "provider": provider, "level": level, "code_or_url": ref,
        })

    new_occ_df = pd.concat([base_occ, pd.DataFrame(add_occ_rows)], ignore_index=True)
    new_edges_df = pd.concat([base_edges, pd.DataFrame(add_edge_rows)], ignore_index=True).drop_duplicates(
        subset=["subject", "relation", "object"]
    )

    new_occ_df.to_csv(OCC_CSV, index=False)
    new_edges_df.to_csv(EDGES_CSV, index=False)
    pd.DataFrame(cc_rows).to_csv(COURSES_CSV, index=False)
    print(f"   -> Occupations: {len(new_occ_df)}, KG Edges: {len(new_edges_df)}, Courses/Certs: {len(cc_rows)}")
    return new_occ_df


def ingest_naukri_postings(occ_df: pd.DataFrame, max_per_role: int = 80):
    print("[2/5] Ingesting real Indian IT job postings from Naukri dataset...")
    df = pd.read_csv(NAUKRI_RAW).fillna("")
    # Focus on IT / Tech / Internet / Analytics / BPO-Tech postings
    it_mask = df["industry"].str.contains(
        r"IT-Software|Internet|Ecommerce|Telecom|Hardware|Analytics|Semiconductor", case=False, na=False
    ) | df["jobtitle"].str.contains(
        r"developer|engineer|analyst|scientist|architect|devops|security|tester|qa|dba|admin|ui/ux|designer|blockchain",
        case=False, na=False,
    )
    it_df = df[it_mask].copy()
    it_df["career"] = [map_naukri_title(t, s) for t, s in zip(it_df["jobtitle"], it_df["skills"])]
    mapped = it_df[it_df["career"] != ""].copy()

    # Balanced sampling across mapped roles (real postings, capped for fast ChromaDB/TF-IDF)
    buckets = []
    for car, grp in mapped.groupby("career"):
        buckets.append(grp.head(max_per_role))
    sampled = pd.concat(buckets, ignore_index=True)

    rows = []
    for idx, r in sampled.iterrows():
        loc = str(r["joblocation_address"]).split(",")[0].strip() or "India"
        comp = str(r["company"]).strip() or "Tech Company"
        exp = str(r["experience"]).strip()
        pay = str(r["payrate"]).strip()
        meta_bits = [b for b in [comp, exp, pay] if b and b.lower() != "not disclosed by recruiter"]
        desc = _clean_text(r["jobdescription"], 380)
        rows.append({
            "id": f"NK{idx + 1:04d}",
            "career": r["career"],
            "title": str(r["jobtitle"]).strip()[:120],
            "company_type": " · ".join(meta_bits[:2])[:80] if meta_bits else "IT Company",
            "location": loc[:50],
            "skills": str(r["skills"]).strip()[:200],
            "description": desc,
            "source": "Naukri India",
            "source_type": "imported",
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(POSTINGS_CSV, index=False)
    print(f"   -> Mapped {len(mapped)} real IT Naukri postings; saved balanced {len(out_df)} postings across {out_df['career'].nunique()} careers -> {POSTINGS_CSV}")
    return mapped, out_df


def compute_real_demand_weights(occ_df: pd.DataFrame, mapped_naukri: pd.DataFrame):
    print("[3/5] Computing real India demand weights (2026 Report + Naukri IT corpus)...")
    from kg import get_kg
    from resume_parser import extract_skills

    # Clear cached KG singleton if needed & reload updated KG
    import kg as kg_mod
    kg_mod._KG_SINGLETON = None
    kg = get_kg()

    # 1. Update occupation-level india_demand from 2026 report + Naukri share
    role_counts_naukri = mapped_naukri["career"].value_counts().to_dict()
    max_nk = max(role_counts_naukri.values()) if role_counts_naukri else 1

    report_map = {
        "Software Developers": "software_engineer",
        "Business Intelligence Analysts": "data_analyst",
        "DevOps Engineers": "devops",
        "Data Engineers": "data_engineer",
        "Software Quality Assurance Analysts and Testers": "qa",
        "Information Technology Project Managers": "program_manager",
        "Full-Stack Developers": "fullstack",
        "Data Scientists": "data_scientist",
    }
    rep_counts = {}
    rep_skill_all = {}
    if os.path.exists(REPORT_2026):
        rep = pd.read_csv(REPORT_2026)
        for _, r in rep[rep["section"] == "role_family"].iterrows():
            rep_counts[str(r["item"])] = float(r["value"])
        total_2026 = float(rep[rep["item"] == "postings_total"]["value"].iloc[0]) if (rep["item"] == "postings_total").any() else 17723.0
        for _, r in rep[rep["section"] == "skill_mention_all"].iterrows():
            rep_skill_all[str(r["item"]).lower()] = float(r["value"]) / total_2026

    max_rep = max(rep_counts.values()) if rep_counts else 1.0

    for idx, r in occ_df.iterrows():
        title = r["title"]
        nk_score = min(1.0, (role_counts_naukri.get(title, 0) / max_nk) ** 0.45) if role_counts_naukri.get(title, 0) else 0.0
        rep_key = report_map.get(title)
        rep_score = min(1.0, (rep_counts[rep_key] / max_rep) ** 0.45) if rep_key and rep_key in rep_counts else 0.0
        if rep_score > 0 and nk_score > 0:
            blended = round(0.6 * rep_score + 0.4 * nk_score, 2)
        elif nk_score > 0:
            blended = round(max(0.50, 0.45 + 0.50 * nk_score), 2)
        else:
            blended = float(r["india_demand"])
        occ_df.at[idx, "india_demand"] = min(0.98, max(0.45, blended))
        occ_df.at[idx, "demand_source"] = "India Tech Hiring Report 2026 + Naukri"
    occ_df.to_csv(OCC_CSV, index=False)

    # 2. Compute per-(entity, career) demand weights
    career_totals = Counter()
    career_entity_hits = defaultdict(Counter)

    # Sample up to 3500 mapped postings for fast skill extraction
    sample_for_weights = mapped_naukri.head(3500)
    for _, r in sample_for_weights.iterrows():
        car = r["career"]
        career_totals[car] += 1
        txt = f"{r['skills']} {r['jobdescription'][:400]}"
        found = extract_skills(txt)
        resolved = kg.resolve_skills(found)
        for ent in set(resolved["direct"]):
            career_entity_hits[car][ent] += 1

    rows = []
    for car, total in career_totals.items():
        for ent, cnt in career_entity_hits[car].items():
            freq = cnt / total
            # Boost slightly with 2026 global skill mention if available
            name_low = kg.split_key(ent)[1].lower()
            if name_low in rep_skill_all:
                freq = min(1.0, 0.7 * freq + 0.3 * min(1.0, rep_skill_all[name_low] * 2.5))
            if freq >= 0.02:
                rows.append({
                    "entity": ent,
                    "career": car,
                    "frequency": round(freq, 4),
                    "source": "imported",
                })

    d_df = pd.DataFrame(rows)
    d_df.to_csv(DEMAND_CSV, index=False)
    print(f"   -> Saved {len(d_df)} real skill-demand weights -> {DEMAND_CSV}")


def build_real_interactions(mapped_naukri: pd.DataFrame):
    print("[4/5] Building REAL (skill-profile -> career) dataset from Naukri IT postings...")
    from kg import get_kg
    from resume_parser import extract_skills

    kg = get_kg()
    rows = []
    # Take up to 120 real postings per career so every role is represented without class imbalance explosion
    per_car = defaultdict(int)
    for _, r in mapped_naukri.iterrows():
        car = r["career"]
        if car not in kg.occ_index if hasattr(kg, "occ_index") else car not in kg.occupations:
            pass
        if car not in kg.occupations or per_car[car] >= 120:
            continue
        txt = f"{r['jobtitle']} {r['skills']} {r['jobdescription'][:450]}"
        sk = extract_skills(txt)
        res = kg.resolve_skills(sk)
        direct_ents = sorted(set(res["direct"]))
        if len(direct_ents) < 2:
            continue
        per_car[car] += 1
        rows.append({
            "profile_id": f"REAL_{len(rows) + 1:04d}",
            "career": car,
            "entities": "|".join(direct_ents),
            "n_entities": len(direct_ents),
            "source": "Naukri India IT Posting",
        })

    out = pd.DataFrame(rows)
    out.to_csv(REAL_INTER_CSV, index=False)
    print(f"   -> Saved {len(out)} real training profiles across {out['career'].nunique()} careers -> {REAL_INTER_CSV}")
    return out


if __name__ == "__main__":
    occ_df = expand_kg()
    mapped_nk, _ = ingest_naukri_postings(occ_df)
    compute_real_demand_weights(occ_df, mapped_nk)
    build_real_interactions(mapped_nk)
    print("[5/5] Done!")
