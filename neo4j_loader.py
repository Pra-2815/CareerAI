"""
neo4j_loader.py - OPTIONAL: load the CareerAI knowledge graph into Neo4j (for showing the graph
in Neo4j Browser).  The app itself does NOT need Neo4j - it reads data/kg_edges.csv directly.

Fixes compared with the old dbneo.py: the import was `from dbneo import GraphDatabase` (the file
importing itself) - it must be `from neo4j import GraphDatabase`; the password is no longer
hard-coded; nodes now carry proper labels (Occupation, Skill, Knowledge, Technology, Category).

    pip install neo4j
    set NEO4J_PASSWORD=your_password          (Windows)   |   export NEO4J_PASSWORD=...  (Mac/Linux)
    python neo4j_loader.py
Optional env vars: NEO4J_URI (default neo4j://127.0.0.1:7687), NEO4J_USER (neo4j), NEO4J_DB (career)
"""
import os

import pandas as pd
from neo4j import GraphDatabase

URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD")
DB = os.getenv("NEO4J_DB", "career")

# relation -> (source label, target label)
SCHEMA = {"HAS_SKILL": ("Occupation", "Skill"), "HAS_KNOWLEDGE": ("Occupation", "Knowledge"),
          "USES_SOFTWARE": ("Occupation", "Category"), "USES_TECHNOLOGY": ("Occupation", "Technology"),
          "IS_A": ("Technology", "Category"),
          "RECOMMENDED_COURSE": ("Technology", "Course"),
          "CERTIFIED_BY": ("Technology", "Certification")}

if not PASSWORD:
    raise SystemExit("Set the NEO4J_PASSWORD environment variable first.")

edges = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kg_edges.csv"))
driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
with driver.session(database=DB) as session:
    for rel, (src, dst) in SCHEMA.items():
        rows = edges[edges["relation"] == rel][["subject", "object", "weight", "hot", "in_demand"]]
        rows = rows.rename(columns={"subject": "s", "object": "o"}).to_dict("records")
        session.run(f"UNWIND $rows AS r MERGE (a:{src} {{name: r.s}}) MERGE (b:{dst} {{name: r.o}}) "
                    f"MERGE (a)-[e:{rel}]->(b) SET e.weight = r.weight, e.hot = r.hot, e.in_demand = r.in_demand",
                    rows=rows)
        print(f"{rel}: {len(rows)} relationships loaded")
driver.close()
print("Knowledge graph imported into Neo4j database:", DB)
