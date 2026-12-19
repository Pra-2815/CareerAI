"""
kg.py - Knowledge Graph layer of CareerAI.

Loads the O*NET-based Knowledge Graph (data/kg_edges.csv + data/occupations.csv) built
from your KG project and exposes:

  * occupations + their weighted skills / knowledge / software categories / technologies
  * IDF statistics (how discriminative each technology is across the 24 occupations)
  * resolve_skills(): maps free-text skills ("ML", "js", "k8s") onto KG nodes
  * core_stack() / skill_gap(): what a career needs and what the student is missing
  * subgraph_dot(): a Graphviz DOT string for the Student -> Skill -> Career path diagram

Node types:   occupation | skill | knowledge | tech | category
Relations:    HAS_SKILL, HAS_KNOWLEDGE, USES_SOFTWARE, USES_TECHNOLOGY, IS_A
Entity keys:  "<type>:<name>"   e.g.  "tech:Python", "knowledge:Mathematics"
"""

import difflib
import math
import os
import re
from collections import defaultdict
from functools import lru_cache

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Office-type software every IT person "has"; useless as a recommendation or a gap.
TRIVIAL_CATEGORIES = {
    "Office suite software", "Spreadsheet software", "Presentation software",
    "Word processing software", "Electronic mail software", "Calendar and scheduling software",
    "Video conferencing software", "Document management software", "Instant messaging software",
    "Web browser software", "Internet browser software", "Operating system software",
    "Desktop communications software", "Project management software",
}
TRIVIAL_TECH = {"Microsoft Office", "Microsoft Excel", "Microsoft PowerPoint", "Microsoft Word",
                "Microsoft Outlook", "Microsoft Teams", "Microsoft Windows", "Microsoft Access",
                "Microsoft Visio", "Microsoft SharePoint", "Microsoft Project", "Apple Safari",
                "Cisco Webex", "Google Chrome", "Mozilla Firefox", "Slack", "Zoom"}

# Short spellings people use in resumes -> KG node name (type inferred from the KG)
MANUAL_ALIASES = {
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "reactjs": "React", "react js": "React", "react.js": "React",
    "vuejs": "Vue.js", "vue": "Vue.js", "angularjs": "Angular", "angular js": "Angular",
    "k8s": "Kubernetes", "postgres": "PostgreSQL", "postgre sql": "PostgreSQL",
    "mongo": "MongoDB", "mongo db": "MongoDB", "mysql": "MySQL", "ms sql": "Microsoft SQL Server",
    "sql server": "Microsoft SQL Server", "mssql": "Microsoft SQL Server",
    "sklearn": "Scikit-learn", "scikit learn": "Scikit-learn", "scikit-learn": "Scikit-learn",
    "tf": "TensorFlow", "tensorflow": "TensorFlow", "torch": "PyTorch", "pytorch": "PyTorch",
    "py": "Python", "python3": "Python", "python 3": "Python",
    "golang": "Go", "c sharp": "C#", "csharp": "C#", "cpp": "C++", "c plus plus": "C++",
    "ms excel": "Microsoft Excel", "excel": "Microsoft Excel", "ms office": "Microsoft Office",
    "ms word": "Microsoft Word", "powerpoint": "Microsoft PowerPoint",
    "power bi": "Microsoft Power BI", "powerbi": "Microsoft Power BI",
    "jira": "Atlassian JIRA", "github": "GitHub", "git hub": "GitHub", "gitlab": "GitLab",
    "terraform": "IBM Terraform", "jenkins": "Jenkins CI", "powershell": "Microsoft PowerShell",
    "aws": "AWS", "amazon web services": "AWS", "azure": "Azure", "microsoft azure": "Azure",
    "html5": "HTML", "html": "HTML", "css3": "CSS", "css": "CSS",
    "rest api": "RESTful API", "rest apis": "RESTful API", "restful apis": "RESTful API",
    "rest": "RESTful API", "json": "JSON", "xml": "XML", "sql": "SQL", "pl/sql": "Oracle PL/SQL", "plsql": "Oracle PL/SQL", "oracle": "Oracle Database", "oracle db": "Oracle Database", "oracle database": "Oracle Database", "splunk": "Splunk Enterprise", "tableau": "Tableau", "google cloud": "Google Cloud", "gcp": "Google Cloud", "google cloud platform": "Google Cloud", "jupyter notebook": "Jupyter Notebook", "jupyter": "Jupyter", "wireshark": "Wireshark", "metasploit": "Metasploit", "burp suite": "Portswigger BurP Suite", "nessus": "Tenable Nessus", "hadoop": "Hadoop", "spark": "Spark", "pyspark": "PySpark", "airflow": "Airflow", "kafka": "Kafka", "looker": "Google Looker Analytics", "react native": "React Native", "springboot": "Spring Boot", "spring": "Spring Framework", "express": None, "dotnet": ".NET Framework", ".net": ".NET Framework",
    "numpy": "NumPy", "pandas": "pandas", "kali": "Kali Linux", "bash": "Bash",
    "shell scripting": "Shell script", "shell": "Shell script",
    "ci/cd": "Jenkins CI", "dsa": None, "oops": None, "oop": None,
    # soft / O*NET skill & knowledge names
    "communication": "Speaking", "communication skills": "Speaking", "public speaking": "Speaking",
    "technical writing": "Writing", "report writing": "Writing", "problem solving": "Critical Thinking",
    "problem-solving": "Critical Thinking", "analytical thinking": "Critical Thinking",
    "analytical skills": "Critical Thinking", "critical thinking": "Critical Thinking",
    "listening": "Active Listening", "learning": "Active Learning", "maths": "Mathematics",
    "math": "Mathematics", "mathematics": "Mathematics", "science": "Science",
}

# Generic concept -> KG nodes that implement it. A concept earns PARTIAL credit (CONCEPT_WEIGHT)
# for each target, because "knows Machine Learning" is weaker evidence than "uses TensorFlow".
CONCEPT_WEIGHT = 0.6
CONCEPTS = {
    "machine learning": ["TensorFlow", "PyTorch", "Scikit-learn", "Keras"],
    "ml": ["TensorFlow", "PyTorch", "Scikit-learn", "Keras"],
    "deep learning": ["TensorFlow", "PyTorch", "Keras"],
    "artificial intelligence": ["TensorFlow", "PyTorch", "Scikit-learn"],
    "ai": ["TensorFlow", "PyTorch", "Scikit-learn"],
    "nlp": ["Hugging Face", "PyTorch", "TensorFlow"],
    "natural language processing": ["Hugging Face", "PyTorch", "TensorFlow"],
    "generative ai": ["Hugging Face", "LangChain", "PyTorch"],
    "llm": ["Hugging Face", "LangChain", "PyTorch"],
    "data science": ["Python", "pandas", "NumPy", "Scikit-learn", "Tableau", "SQL"],
    "data analysis": ["Python", "pandas", "NumPy", "Tableau", "SQL", "Microsoft Power BI"],
    "data analytics": ["Python", "pandas", "Tableau", "SQL", "Microsoft Power BI"],
    "data visualization": ["Tableau", "Microsoft Power BI", "Google Looker Analytics"],
    "statistics": ["R", "SAS", "Mathematics"],
    "big data": ["Hadoop", "Spark", "Kafka"],
    "data engineering": ["Spark", "Kafka", "Airflow", "SQL", "Snowflake"],
    "data warehousing": ["Snowflake", "SQL", "Teradata Database"],
    "web development": ["HTML", "CSS", "JavaScript"],
    "web design": ["HTML", "CSS", "Figma"],
    "frontend": ["HTML", "CSS", "JavaScript", "React"],
    "front end": ["HTML", "CSS", "JavaScript", "React"],
    "front-end": ["HTML", "CSS", "JavaScript", "React"],
    "backend": ["Node.js", "Spring Boot", "Django", "Flask", "SQL"],
    "back end": ["Node.js", "Spring Boot", "Django", "Flask", "SQL"],
    "back-end": ["Node.js", "Spring Boot", "Django", "Flask", "SQL"],
    "full stack": ["HTML", "CSS", "JavaScript", "React", "Node.js", "SQL"],
    "fullstack": ["HTML", "CSS", "JavaScript", "React", "Node.js", "SQL"],
    "cloud": ["AWS", "Azure", "Docker"],
    "cloud computing": ["AWS", "Azure", "Docker"],
    "devops": ["Docker", "Kubernetes", "Jenkins CI", "Git", "IBM Terraform", "Ansible"],
    "containerization": ["Docker", "Kubernetes"],
    "cybersecurity": ["Kali Linux", "Wireshark", "Splunk Enterprise", "Firewall"],
    "cyber security": ["Kali Linux", "Wireshark", "Splunk Enterprise", "Firewall"],
    "information security": ["Splunk Enterprise", "Firewall", "Wireshark"],
    "network security": ["Firewall", "Wireshark", "Splunk Enterprise"],
    "ethical hacking": ["Kali Linux", "Metasploit", "Wireshark"],
    "penetration testing": ["Kali Linux", "Metasploit", "Wireshark"],
    "networking": ["Cisco IOS", "BGP", "Firewall", "Wireshark"],
    "computer networks": ["Cisco IOS", "BGP", "Firewall", "Wireshark"],
    "database": ["SQL", "MySQL", "PostgreSQL", "MongoDB"],
    "databases": ["SQL", "MySQL", "PostgreSQL", "MongoDB"],
    "dbms": ["SQL", "MySQL", "PostgreSQL"],
    "rdbms": ["SQL", "MySQL", "PostgreSQL"],
    "nosql": ["MongoDB", "NoSQL", "Redis"],
    "software testing": ["Selenium", "JUnit", "TestNG", "Postman"],
    "testing": ["Selenium", "JUnit", "TestNG", "Postman"],
    "automation testing": ["Selenium", "TestNG", "Postman"],
    "manual testing": ["Atlassian JIRA", "Postman"],
    "qa": ["Selenium", "Atlassian JIRA", "Postman"],
    "version control": ["Git", "GitHub"],
    "ui/ux": ["Figma", "Adobe Photoshop"],
    "ui design": ["Figma", "Adobe Photoshop"],
    "ux design": ["Figma"],
    "ui ux": ["Figma", "Adobe Photoshop"],
    "mobile development": ["Android", "Kotlin", "Swift", "React Native"],
    "android development": ["Android", "Kotlin"],
    "project management": ["Atlassian JIRA", "Microsoft Project"],
    "agile": ["Atlassian JIRA"],
    "scrum": ["Atlassian JIRA"],
    "system administration": ["Linux", "Bash", "Microsoft PowerShell"],
    "linux administration": ["Linux", "Bash", "Red Hat Enterprise Linux"],
    "embedded systems": ["C", "C++", "MATLAB"],
    "iot": ["C", "C++", "Python"],
    "object oriented programming": ["Java", "C++", "Python"],
    "data structures": ["Java", "C++", "Python"],
    "algorithms": ["Java", "C++", "Python"],
}

VOCAB_EXTRA = ["Linux", "UNIX", "Bash", "Vue.js", "Kotlin", "Swift", "Android", "Redis", "Maven", "Postman",
               "Cisco IOS", "Kali Linux", "Wireshark", "VMware", "Jupyter", "Jupyter Notebook", "Metasploit",
               "Bootstrap", "Flask", "Django", "Keras", "Looker", "Google Cloud", "Oracle Cloud", "Jest",
               "Tomcat", "Terraform", "Ansible", "Microsoft Power BI", "Nagios", "Snort", "Tcpdump"]
VOCAB_EXCLUDE = {"Web application", "Web application framework", "Web server", "Software development tools",
                 "ODS", "CMS", "LMS", "SPICE", "SSO", "Epic Systems", "MEDITECH", "eMASS", "Chef",
                 "Trimble SketchUp Pro", "ESRI ArcGIS", "PCI Express PCIe", "Google Analytics",
                 "Autodesk AutoCAD", "Salesforce", "Dassault Systemes SolidWorks"}

# A technology name only counts as an *automatic* resume hit if it is not an everyday word.
AMBIGUOUS_FOR_TEXT_SCAN = {"go", "r", "c", "bi", "mq", "ai", "ml", "qa", "it", "swift", "science",
                           "writing", "speaking", "learning", "monitoring", "math", "maths", "rest",
                           "shell", "vue", "node", "tf", "py", "ts", "js", "mongo", "kali", "excel",
                           "design", "firewall", "android", "react", "spark", "ruby", "scala", "cloud", "testing", "database",
                           "databases", "networking", "backend", "frontend", "front end", "back end", "algorithms",
                           "statistics", "agile", "scrum"}


def _norm(s: str) -> str:
    """Lower-case, collapse whitespace; keep + # . / - which matter in tech names."""
    s = str(s).strip().lower()
    s = re.sub(r"[\u2013\u2014_]", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" ,;:|()[]{}\"'")


class KnowledgeGraph:
    def __init__(self, data_dir: str = DATA_DIR):
        edges = pd.read_csv(os.path.join(data_dir, "kg_edges.csv"))
        occs = pd.read_csv(os.path.join(data_dir, "occupations.csv"))
        self.edges = edges

        # ---- occupations -------------------------------------------------
        self.occupations = list(occs["title"])
        self.occ_info = {
            r.title: {"code": r.code, "description": r.description,
                      "india_demand": float(r.india_demand)}
            for r in occs.itertuples()
        }

        # ---- per-occupation adjacency -----------------------------------
        self.skills = defaultdict(dict)      # occ -> {skill: importance(1-5)}
        self.knowledge = defaultdict(dict)   # occ -> {knowledge: importance(1-5)}
        self.categories = defaultdict(set)   # occ -> {software category}
        self.tech = defaultdict(dict)        # occ -> {tech: (hot, in_demand)}
        self.tech_category = {}              # tech -> software category
        self.courses = defaultdict(list)     # tech/entity -> [course title]
        self.certifications = defaultdict(list)  # tech/entity -> [cert title]
        for r in edges.itertuples():
            if r.relation == "HAS_SKILL":
                self.skills[r.subject][r.object] = float(r.weight)
            elif r.relation == "HAS_KNOWLEDGE":
                self.knowledge[r.subject][r.object] = float(r.weight)
            elif r.relation == "USES_SOFTWARE":
                self.categories[r.subject].add(r.object)
            elif r.relation == "USES_TECHNOLOGY":
                self.tech[r.subject][r.object] = (int(r.hot), int(r.in_demand))
            elif r.relation == "IS_A":
                self.tech_category.setdefault(r.subject, r.object)
            elif r.relation == "RECOMMENDED_COURSE":
                self.courses[r.subject].append(str(r.object))
            elif r.relation == "CERTIFIED_BY":
                self.certifications[r.subject].append(str(r.object))

        # Structured course/cert table (optional Phase-2 catalog)
        self.courses_certs = {}
        cc_csv = os.path.join(data_dir, "courses_certs.csv")
        if os.path.exists(cc_csv):
            try:
                cc_df = pd.read_csv(cc_csv).fillna("")
                for cr in cc_df.itertuples():
                    self.courses_certs.setdefault(str(cr.entity), []).append({
                        "type": str(cr.type),
                        "title": str(cr.title),
                        "provider": str(cr.provider),
                        "level": str(cr.level),
                        "ref": str(cr.code_or_url),
                    })
            except Exception:
                pass

        # ---- entity universe & IDF --------------------------------------
        ents = set()
        for o in self.occupations:
            ents.update(f"skill:{k}" for k in self.skills[o])
            ents.update(f"knowledge:{k}" for k in self.knowledge[o])
            ents.update(f"tech:{k}" for k in self.tech[o])
        self.entities = sorted(ents)
        self.ent_index = {e: i for i, e in enumerate(self.entities)}

        n_occ = len(self.occupations)
        df = defaultdict(int)
        for o in self.occupations:
            for e in self._occ_entities(o):
                df[e] += 1
        # smooth IDF; ubiquitous nodes (Python: 23/24) ~1.0, rare ones (TensorFlow: 3/24) ~3
        self.idf = {e: math.log((n_occ + 1) / (df[e] + 1)) + 1.0 for e in self.entities}
        self.df = dict(df)

        # ---- alias table for skill normalisation -------------------------
        self._build_aliases()
        self._core_cache = {}
        self._vocab = None

        # ---- India skill-demand weights ---------------------------------
        self.beta = 0.5
        self.demand_weights = {}    # (occ, entity) -> freq, (occ, name) -> freq
        self.demand_source = "manual prior (fallback)"
        demand_csv = os.path.join(data_dir, "india_demand_weights.csv")
        if os.path.exists(demand_csv):
            try:
                d_df = pd.read_csv(demand_csv).fillna("")
                if not d_df.empty:
                    sources = set(d_df["source"].dropna().unique())
                    if "imported" in sources:
                        self.demand_source = "imported"
                    elif "sample postings" in sources:
                        self.demand_source = "sample postings"
                    else:
                        self.demand_source = list(sources)[0] if sources else "manual prior (fallback)"
                    for r in d_df.itertuples():
                        car = str(r.career)
                        ent = str(r.entity)
                        fr = float(r.frequency)
                        self.demand_weights[(car, ent)] = fr
                        _, name = self.split_key(ent)
                        if name:
                            self.demand_weights[(car, name)] = fr
                            self.demand_weights[(car, f"tech:{name}")] = fr
            except Exception:
                pass


    # ------------------------------------------------------------------ helpers
    def _occ_entities(self, occ):
        yield from (f"skill:{k}" for k in self.skills[occ])
        yield from (f"knowledge:{k}" for k in self.knowledge[occ])
        yield from (f"tech:{k}" for k in self.tech[occ])

    @staticmethod
    def split_key(key: str):
        t, _, name = key.partition(":")
        return t, name

    def has_node(self, name: str):
        """Return all entity keys that carry this exact name (e.g. Mathematics -> skill+knowledge)."""
        return [k for k in (f"tech:{name}", f"skill:{name}", f"knowledge:{name}") if k in self.ent_index]

    # ------------------------------------------------------------ alias table
    def _build_aliases(self):
        alias = {}  # normalised surface form -> [entity keys]

        def add(surface, keys):
            n = _norm(surface)
            if n and keys:
                alias.setdefault(n, [])
                for k in keys:
                    if k not in alias[n]:
                        alias[n].append(k)

        for key in self.entities:
            _, name = self.split_key(key)
            add(name, [key] if not key.startswith(("skill:", "knowledge:")) else self.has_node(name))
            if key.startswith("tech:"):
                last = name.split()[-1] if name.split() else ""
                if len(name.split()) >= 2 and len(last) >= 3 and last.isupper() and last.isalpha():
                    add(last, [key])          # "Subversion SVN" -> svn, "... SSIS" -> ssis
                for pre in ("Microsoft ", "Atlassian ", "IBM ", "Oracle ", "Red Hat ", "Apache ", "Google "):
                    if name.startswith(pre) and len(name) > len(pre) + 2:
                        add(name[len(pre):], [key])
        for surface, target in MANUAL_ALIASES.items():
            if target:
                add(surface, self.has_node(target))
        self.alias = alias

        concept = {}
        for surface, targets in CONCEPTS.items():
            keys = []
            for t in targets:
                keys.extend(k for k in self.has_node(t) if k.startswith("tech:") or k.startswith("knowledge:"))
            if keys:
                concept[_norm(surface)] = keys
        self.concept = concept
        self._alias_keys = [a for a in alias if len(a) >= 4]

    # -------------------------------------------------------- skill normaliser
    def resolve_skills(self, raw_skills):
        """
        Map free-text skills onto KG nodes.

        Returns dict:
          direct   : {entity_key: 1.0}        exact / alias / fuzzy matches
          concept  : {entity_key: 0.6}        implied by generic concepts (e.g. "machine learning")
          mapping  : [(input, [display names], kind)]  for showing the user what happened
          unmatched: [input, ...]             skills that do not exist in the (O*NET) KG
        """
        direct, concept, mapping, unmatched = {}, {}, [], []
        seen = set()
        for raw in raw_skills or []:
            n = _norm(raw)
            if not n or n in seen:
                continue
            seen.add(n)
            keys, kind = self.alias.get(n), "exact"
            if keys:
                for k in keys:
                    direct[k] = 1.0
                names = [self.split_key(k)[1] for k in keys]
                if n in self.concept:     # generic word that is ALSO a concept ("database", "testing")
                    for k in self.concept[n]:
                        if k not in direct:
                            concept[k] = max(concept.get(k, 0), CONCEPT_WEIGHT)
                    names += [self.split_key(k)[1] for k in self.concept[n]]
                mapping.append((raw, names, kind))
                continue
            keys = self.concept.get(n)
            if keys:
                for k in keys:
                    if k not in direct:
                        concept[k] = max(concept.get(k, 0), CONCEPT_WEIGHT)
                mapping.append((raw, [self.split_key(k)[1] for k in keys], "concept"))
                continue
            if len(n) >= 4:
                close = difflib.get_close_matches(n, self._alias_keys, n=1, cutoff=0.9)
                if close:
                    for k in self.alias[close[0]]:
                        direct[k] = 1.0
                    mapping.append((raw, [self.split_key(k)[1] for k in self.alias[close[0]]], "fuzzy"))
                    continue
            unmatched.append(raw)
        # direct evidence beats concept-implied evidence
        for k in list(concept):
            if k in direct:
                del concept[k]
        return {"direct": direct, "concept": concept, "mapping": mapping, "unmatched": unmatched}

    def student_vector(self, resolved: dict) -> dict:
        v = dict(resolved["concept"])
        v.update(resolved["direct"])
        return v

    def get_demand_frequency(self, occ: str, key_or_name: str) -> float:
        """Return the observed posting frequency for this entity under this career (0.0 if none)."""
        if (occ, key_or_name) in self.demand_weights:
            return self.demand_weights[(occ, key_or_name)]
        t, name = self.split_key(key_or_name)
        if name and (occ, name) in self.demand_weights:
            return self.demand_weights[(occ, name)]
        if name and (occ, f"tech:{name}") in self.demand_weights:
            return self.demand_weights[(occ, f"tech:{name}")]
        return 0.0

    # ------------------------------------------------------------ career data
    def career_weight(self, occ: str, key: str, beta: float | None = None) -> float:
        """Weight of an entity inside a career profile.
        tech      : IDF x market multiplier (In-Demand x2, Hot x1.5 on top of 1; unflagged = 0.6)
        skill     : IDF x importance/5        knowledge: IDF x importance/5

        Reweighted by India skill-demand frequency:
        weight * (1 + beta * frequency), beta configurable (default 0.5).
        Falls back to base weight when beta=0 or frequency=0.
        """
        if beta is None:
            beta = self.beta
        t, name = self.split_key(key)
        idf = self.idf[key]
        if t == "tech":
            hot, ind = self.tech[occ].get(name, (0, 0))
            mult = 0.6 if not (hot or ind) else (1.0 + 1.0 * ind + 0.5 * hot)
            w = idf * mult
            freq = self.get_demand_frequency(occ, key)
            if freq > 0 and beta > 0:
                w = w * (1.0 + beta * freq)
            return w
        if t == "skill":
            importance = self.skills[occ].get(name, 1.0)
            w = idf * importance / 5.0
            freq = self.get_demand_frequency(occ, key)
            if freq > 0 and beta > 0:
                w = w * (1.0 + beta * freq)
            return w
        return idf * self.knowledge[occ][name] / 5.0

    def career_profile(self, occ: str, beta: float | None = None) -> dict:
        """entity_key -> weight for one occupation.  ALL technologies are kept (rare security
        tools such as Kali Linux carry no O*NET flag but are the best discriminators); generic
        office software is dropped."""
        prof = {}
        for key in self._occ_entities(occ):
            t, name = self.split_key(key)
            if t == "tech" and (name in TRIVIAL_TECH or self.tech_category.get(name) in TRIVIAL_CATEGORIES):
                continue
            prof[key] = self.career_weight(occ, key, beta=beta)
        return prof

    def core_stack(self, occ: str, n: int = 15):
        """The n most important technologies for a career: In-Demand first, then Hot, then
        the ones used across many IT roles (core tools), excluding generic office software."""
        if (occ, n) in self._core_cache:
            return self._core_cache[(occ, n)]
        rows = []
        for name, (hot, ind) in self.tech[occ].items():
            if name in TRIVIAL_TECH or self.tech_category.get(name) in TRIVIAL_CATEGORIES:
                continue
            if not (hot or ind):
                continue
            df = self.df.get(f"tech:{name}", 1)
            # in-demand + hot flags dominate; popularity inside IT breaks ties
            score = 3 * ind + 2 * hot + df / len(self.occupations)
            rows.append((score, name, hot, ind))
        rows.sort(key=lambda r: (-r[0], r[1]))
        out = [{"name": r[1], "hot": bool(r[2]), "in_demand": bool(r[3])} for r in rows[:n]]
        self._core_cache[(occ, n)] = out
        return out

    def top_knowledge(self, occ: str, n: int = 4):
        items = sorted(self.knowledge[occ].items(), key=lambda kv: -kv[1])
        return [k for k, _ in items[:n]]

    def top_skills(self, occ: str, n: int = 4):
        items = sorted(self.skills[occ].items(), key=lambda kv: -kv[1])
        return [k for k, _ in items[:n]]

    # --------------------------------------------------- matched evidence & gap
    def matched_entities(self, occ: str, student_vec: dict):
        """Student entities that exist in this career's profile, strongest first.
        Returns list of dicts {name, type, weight, credit} (credit = 1.0 direct, 0.6 concept)."""
        prof = self.career_profile(occ)
        out = []
        for key, credit in student_vec.items():
            if key in prof:
                t, name = self.split_key(key)
                out.append({"name": name, "type": t, "weight": prof[key], "credit": credit})
        out.sort(key=lambda d: -d["weight"] * d["credit"])
        return out

    def skill_gap(self, occ: str, student_vec: dict, n: int = 8):
        """Core technologies of the career that the student does not (fully) have."""
        gap = []
        for item in self.core_stack(occ, n=25):
            key = f"tech:{item['name']}"
            if student_vec.get(key, 0.0) < 1.0:
                gap.append(item)
        return gap[:n]

    def readiness(self, occ: str, student_vec: dict, n: int = 15) -> float:
        core = self.core_stack(occ, n)
        if not core:
            return 0.0
        got = sum(student_vec.get(f"tech:{c['name']}", 0.0) for c in core)
        return min(1.0, got / len(core))

    # --------------------------------------------------------------- vocabulary
    def vocabulary(self):
        """Friendly, market-relevant technology names offered in the manual skill picker and
        used as the whitelist when scanning free resume text.  Built from: (1) the Hot/In-Demand
        core stack of every career, (2) every technology reachable through the alias / concept
        tables, (3) a few widely-used tools O*NET does not flag.  Long, odd or generic O*NET
        strings (e.g. 'Web application framework') are filtered out."""
        if self._vocab is not None:
            return self._vocab
        names = set()
        for occ in self.occupations:
            for item in self.core_stack(occ, 30):
                names.add(item["name"])
        for target in MANUAL_ALIASES.values():
            if target:
                names.update(self.has_node_tech(target))
        for targets in CONCEPTS.values():
            for t in targets:
                names.update(self.has_node_tech(t))
        names.update(n for extra in VOCAB_EXTRA for n in self.has_node_tech(extra))
        names = {n for n in names
                 if n not in VOCAB_EXCLUDE and len(n) <= 26 and len(n.split()) <= 3 and n not in TRIVIAL_TECH}
        self._vocab = sorted(names, key=str.lower)
        return self._vocab

    def has_node_tech(self, name: str):
        return [name] if f"tech:{name}" in self.ent_index else []

    def scan_aliases(self):
        """Alias strings that are safe to look for inside running resume text."""
        vocab_keys = {f"tech:{n}" for n in self.vocabulary()}
        out = {a for a, keys in self.alias.items()
               if any(k in vocab_keys for k in keys) and a not in AMBIGUOUS_FOR_TEXT_SCAN}
        for surface, target in MANUAL_ALIASES.items():          # incl. soft skills like "communication"
            if target and _norm(surface) not in AMBIGUOUS_FOR_TEXT_SCAN and len(_norm(surface)) >= 4:
                out.add(_norm(surface))
        out.update(c for c in self.concept if len(c) >= 4 and c not in AMBIGUOUS_FOR_TEXT_SCAN)
        return {a for a in out if len(a) >= 2}

    # ------------------------------------------------------ visualisation (XAI)
    def subgraph_dot(self, student_name: str, matched, occ: str, gap, max_each: int = 6) -> str:
        """Graphviz DOT: Student -HAS_SKILL-> tech <-USES_TECHNOLOGY- Career, plus missing nodes."""
        def q(s):
            return '"' + str(s).replace('"', "'") + '"'
        lines = ["digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
                 'node [fontname="Helvetica", fontsize=11, style="filled,rounded", shape=box, penwidth=0];',
                 'edge [fontname="Helvetica", fontsize=9, color="#6b7a90"];',
                 f'{q("STUDENT:" + student_name)} [label={q(student_name)}, fillcolor="#1e5799", fontcolor="white", shape=ellipse];',
                 f'{q("CAREER:" + occ)} [label={q(occ)}, fillcolor="#e65100", fontcolor="white", shape=ellipse];']
        for m in matched[:max_each]:
            nid = q("M:" + m["name"])
            lines.append(f'{nid} [label={q(m["name"])}, fillcolor="#e6f4ea", fontcolor="#1e7e34"];')
            lines.append(f'{q("STUDENT:" + student_name)} -> {nid} [label="HAS_SKILL"];')
            lines.append(f'{nid} -> {q("CAREER:" + occ)} [label="REQUIRED_BY", dir=back];')
        for g in gap[:max_each]:
            nid = q("G:" + g["name"])
            lines.append(f'{nid} [label={q(g["name"])}, fillcolor="#fce8e6", fontcolor="#c0392b", style="filled,rounded,dashed", penwidth=1];')
            lines.append(f'{nid} -> {q("CAREER:" + occ)} [label="MISSING", style=dashed, color="#c0392b", dir=back];')
        lines.append("}")
        return "\n".join(lines)

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict:
        rel = self.edges["relation"].value_counts().to_dict()
        return {"occupations": len(self.occupations), "triplets": int(len(self.edges)),
                "relations": rel, "technologies": len({k for k in self.entities if k.startswith("tech:")}),
                "entities": len(self.entities)}


@lru_cache(maxsize=1)
def get_kg() -> KnowledgeGraph:
    return KnowledgeGraph()


if __name__ == "__main__":
    kg = get_kg()
    print(kg.stats())
    r = kg.resolve_skills(["Python", "ML", "js", "k8s", "Communication", "Flutter", "nodejs", "SQL"])
    for m in r["mapping"]:
        print(m)
    print("unmatched:", r["unmatched"])
