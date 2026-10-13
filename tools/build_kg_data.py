"""
build_kg_data.py - rebuilds the CareerAI knowledge-graph files from the RAW O*NET CSVs
(the same files used in your KG project: occupation_data / essential_skills /
knowledge / software_skills).

Why this exists
---------------
The original triplets.csv kept only the *names* of skills / knowledge / software
categories.  Every IT occupation had the same 10 skills and the same 33 knowledge
areas, so nothing could separate one career from another, and concrete technologies
such as Python, Docker or TensorFlow were lost.  This script keeps:
  * the O*NET importance score (1-5) as an edge WEIGHT
  * only knowledge areas that are actually important for the occupation (IM >= 3.0)
  * the concrete technologies (O*NET "Workplace Example") + Hot Technology / In Demand flags

Usage (only needed if you want to regenerate; the output is already shipped):
    python tools/build_kg_data.py --raw "path/to/Majorproject/data"
"""
import argparse
import os
import re

import pandas as pd

IT_CAREERS = [
    "Computer Systems Analysts", "Information Security Analysts",
    "Computer and Information Research Scientists", "Computer Network Support Specialists",
    "Computer User Support Specialists", "Computer Network Architects",
    "Database Administrators", "Database Architects", "Data Warehousing Specialists",
    "Network and Computer Systems Administrators", "Computer Programmers",
    "Software Developers", "Software Quality Assurance Analysts and Testers",
    "Web Developers", "Web and Digital Interface Designers", "Web Administrators",
    "Information Security Engineers", "Computer Systems Engineers/Architects",
    "Information Technology Project Managers", "Data Scientists", "Clinical Data Managers",
    "Computer Hardware Engineers", "Electronics Engineers, Except Computer",
    "Computer Science Teachers, Postsecondary",
]

# India demand prior (0-1). MANUAL ESTIMATES (project novelty: "India re-weighting").
# Replace with values computed from real Naukri / LinkedIn data when available.
INDIA_DEMAND = {
    "Software Developers": 0.95, "Data Scientists": 0.92,
    "Information Security Analysts": 0.85, "Information Security Engineers": 0.84,
    "Web Developers": 0.88, "Web and Digital Interface Designers": 0.80,
    "Web Administrators": 0.72, "Database Administrators": 0.75,
    "Database Architects": 0.73, "Data Warehousing Specialists": 0.70,
    "Computer Network Architects": 0.76,
    "Network and Computer Systems Administrators": 0.74,
    "Computer Network Support Specialists": 0.68, "Computer User Support Specialists": 0.65,
    "Computer Systems Analysts": 0.82, "Computer Systems Engineers/Architects": 0.83,
    "Computer Programmers": 0.87,
    "Computer and Information Research Scientists": 0.78,
    "Computer Hardware Engineers": 0.62,
    "Information Technology Project Managers": 0.86, "Clinical Data Managers": 0.60,
    "Software Quality Assurance Analysts and Testers": 0.81,
    "Electronics Engineers, Except Computer": 0.58,
    "Computer Science Teachers, Postsecondary": 0.55,
}

# Vendor prefixes that are safe to drop because the remaining word is still a real, unique
# product name.  (Blanket stripping is NOT safe: "Oracle Database" -> "Database",
# "Google Cloud" -> "Cloud" would collide with generic words.)
STRIP_ALWAYS = ("Apache ", "The MathWorks ")
STRIP_EXACT = {"Oracle Java": "Java", "Google Angular": "Angular", "Google Android": "Android",
               "Microsoft Azure": "Azure", "Amazon Web Services AWS": "AWS"}
VENDOR_FIRST_WORDS = {"Microsoft", "Oracle", "Adobe", "IBM", "Google", "Apache", "Atlassian", "Cisco",
                      "Amazon", "Red", "Salesforce", "SAP", "Autodesk", "Dassault", "Informatica",
                      "Teradata", "VMware", "Citrix", "Siemens", "Intuit", "Splunk", "Micosoft"}


def display_name(raw: str) -> str:
    """Turn an O*NET workplace example into a short, human/resume-friendly name."""
    s = str(raw).strip()
    s = re.sub(r"\s+software$", "", s, flags=re.I)
    if s in STRIP_EXACT:
        return STRIP_EXACT[s]
    words = s.split()
    # "Structured query language SQL" -> "SQL", "Border Gateway Protocol BGP" -> "BGP"
    if (len(words) >= 3 and re.fullmatch(r"[A-Z][A-Z0-9+#]{1,}", words[-1])
            and words[0] not in VENDOR_FIRST_WORDS):
        return words[-1]
    for p in STRIP_ALWAYS:
        if s.startswith(p) and len(s) > len(p) + 1:
            return s[len(p):]
    return s


def main(raw_dir: str, out_dir: str):
    rd = lambda f: pd.read_csv(os.path.join(raw_dir, f))
    occ, skills, knowledge, software = (rd("occupation_data.csv"), rd("essential_skills.csv"),
                                        rd("knowledge.csv"), rd("software_skills.csv"))
    for d in (occ, skills, knowledge, software):
        d.columns = d.columns.str.strip()

    sel = occ[occ["Title"].isin(IT_CAREERS)][["O*NET-SOC Code", "Title", "Description"]].copy()
    codes = set(sel["O*NET-SOC Code"])
    missing = set(IT_CAREERS) - set(sel["Title"])
    assert not missing, f"Missing occupations in raw data: {missing}"

    rows = []

    sk = skills[skills["O*NET-SOC Code"].isin(codes) & (skills["Scale ID"] == "IM")]
    for _, r in sk.iterrows():
        rows.append((r["Title"], "HAS_SKILL", r["Element Name"], round(float(r["Data Value"]), 2), 0, 0))

    kn = knowledge[knowledge["O*NET-SOC Code"].isin(codes) & (knowledge["Scale ID"] == "IM")]
    kn = kn[kn["Data Value"] >= 3.0]
    for _, r in kn.iterrows():
        rows.append((r["Title"], "HAS_KNOWLEDGE", r["Element Name"], round(float(r["Data Value"]), 2), 0, 0))

    sw = software[software["O*NET-SOC Code"].isin(codes)].copy()
    sw["disp"] = sw["Workplace Example"].map(display_name)
    # occupation -> software category (same relation as the original KG)
    cat = sw[["Title", "Element Name"]].drop_duplicates()
    for _, r in cat.iterrows():
        rows.append((r["Title"], "USES_SOFTWARE", r["Element Name"], 1.0, 0, 0))
    # occupation -> concrete technology (with O*NET Hot Technology / In Demand flags)
    tech = (sw.assign(hot=(sw["Hot Technology"] == "Y").astype(int),
                      ind=(sw["In Demand"] == "Y").astype(int))
              .groupby(["Title", "disp"], as_index=False)
              .agg(hot=("hot", "max"), ind=("ind", "max")))
    for _, r in tech.iterrows():
        rows.append((r["Title"], "USES_TECHNOLOGY", r["disp"], 1.0, int(r["hot"]), int(r["ind"])))
    # technology -> category (IS_A)
    isa = sw[["disp", "Element Name"]].drop_duplicates()
    for _, r in isa.iterrows():
        rows.append((r["disp"], "IS_A", r["Element Name"], 1.0, 0, 0))

    edges = pd.DataFrame(rows, columns=["subject", "relation", "object", "weight", "hot", "in_demand"])
    edges = edges.drop_duplicates(["subject", "relation", "object"])
    os.makedirs(out_dir, exist_ok=True)
    edges.to_csv(os.path.join(out_dir, "kg_edges.csv"), index=False)

    occs = sel.rename(columns={"O*NET-SOC Code": "code", "Title": "title", "Description": "description"})
    occs["india_demand"] = occs["title"].map(INDIA_DEMAND)
    occs["demand_source"] = "manual estimate"
    occs.to_csv(os.path.join(out_dir, "occupations.csv"), index=False)

    print("kg_edges.csv:", len(edges), "edges")
    print(edges["relation"].value_counts().to_string())
    print("occupations.csv:", len(occs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/home/claude/kg/Majorproject/data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    a = ap.parse_args()
    main(a.raw, a.out)
