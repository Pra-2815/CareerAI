# CareerAI — Explainable Career Recommendation (Knowledge Graph + RAG + LLM)

MGIT · Dept. of IT · Batch IT-26-01 · M. Pranuthi & T. Navadeep

---

## 1. Quick Start Commands

### Installation
```bash
# Base installation (standard offline mode, instant setup)
python -m pip install -r requirements.txt
python -m pip install pytest

# Optional: neural embeddings (MiniLM) and persistent vector store (ChromaDB)
python -m pip install -r requirements-full.txt
```

### Document Indexing & Demand Weight Computation
```bash
# Compute India skill-demand weights from data/job_postings.csv and data/job_descriptions/
python scripts/compute_india_demand.py

# Optional: build or refresh the persistent ChromaDB vector store
python scripts/index_documents.py

# Optional: rebuild Knowledge Graph from O*NET source data
python tools/build_kg_data.py
```

### Model Training
```bash
# Train GCN (graph embeddings) and GMF (collaborative filtering) on synthetic students
# Outputs saved to models/checkpoints/gcn.pt, models/checkpoints/gmf.pt, and models/metrics.json
python -m models.train
```

### Run the Application
```bash
# Launch the interactive Streamlit web application
python -m streamlit run app.py
```
App opens in your browser at `http://localhost:8501`. **No API key and no internet are required** — the system runs 100% offline by default.

### Tests & Evaluation
```bash
# Run comprehensive 26-step pre-demo health check
python selftest.py

# Run unit and integration test suite with pytest
python -m pytest tests -v

# Run evaluation benchmarks
python evaluation/evaluate_recommendations.py  # Precision@K, Recall@K, NDCG@K on test split
python evaluation/evaluate_retrieval.py        # Recall@K and MRR on labelled retrieval benchmark
python evaluation/evaluate_grounding.py        # Grounding fidelity across 10 sample profiles
```

---

## 2. What is Real vs Synthetic vs Fallback

To maintain academic and engineering honesty, CareerAI clearly demarcates the provenance of every data source, model, and mechanism:

| Component | Status | Description |
|---|---|---|
| **O*NET Knowledge Graph** | **REAL** | 24 IT occupations, 1,336 technologies, and 8,145 triplets extracted directly from US Department of Labor O*NET databases with In-Demand and Hot-Technology flags. |
| **Resume Parser** | **REAL** | Rule-based parser (`resume_parser.py`) extracting text from PDF, DOCX, and TXT files. Deterministically extracts candidate name, CGPA, experience, and projects. Matches skills against the curated Knowledge Graph vocabulary. |
| **Information Retrieval (RAG)** | **REAL** | Offline TF-IDF index (instant) and dense semantic search (`all-MiniLM-L6-v2` in ChromaDB) searching over real job postings and O*NET career descriptions. |
| **Grounding & Evidence Filter** | **REAL** | Post-processing validator in `llm.py` that inspects AI-generated action steps and removes any step recommending a technology absent from the student's gap table or retrieved evidence. |
| **Skill-Gap & Roadmap Engine** | **REAL** | Rank-based priority assignment (High, Medium, Low) and dynamic timeline phase scaling (`services_gap.py`) based on student's weekly study hours. |
| **Student Profiles for Training** | **SYNTHETIC** | 1,000 synthetic student profiles (`data/synthetic_students.csv`) generated from Knowledge Graph occupational distributions (`models/synthetic_data.py`) with interaction labels. |
| **Recommendation Evaluation** | **SYNTHETIC** | Precision@K, Recall@K, and NDCG@K are measured on the 15% held-out synthetic test set. Real student career transition logs are not available in the public domain. |
| **Recommender Fallback** | **FALLBACK** | If neural checkpoints (`gcn.pt`, `gmf.pt`) are absent or corrupted, the recommender automatically falls back to the baseline TF-IDF cosine similarity + graph propagation + manual demand prior without crashing. |
| **RAG Retrieval Fallback** | **FALLBACK** | If ChromaDB or `sentence-transformers` are unavailable, retrieval automatically defaults to in-memory TF-IDF. |
| **LLM Explanation Fallback** | **FALLBACK** | When cloud APIs (Gemini/Claude) or Ollama are unavailable or unconfigured, the system defaults to the deterministic offline template explainer. |
| **Action Step Fallback** | **FALLBACK** | If LLM-generated steps are rejected by the evidence filter (fewer than 2 valid steps survive), the system automatically substitutes verified action steps generated directly from the student's High-priority skill-gap table. |
| **Demand Weight Fallback** | **FALLBACK** | If `data/india_demand_weights.csv` is absent or $\beta=0.0$, the system falls back to the manual India demand prior. |

---

## 3. Project Limitations

1. **Synthetic Training Data**:
   - Because longitudinal datasets of student resumes and eventual career hiring outcomes are proprietary and unavailable, neural models (GCN + GMF) are trained on synthetic student interaction data. While these models learn graph topological affinity and co-occurrence patterns, evaluation metrics reflect consistency on synthetic distributions, not empirical human placement rates.
2. **Sample Postings Corpus**:
   - The job postings corpus (`data/job_postings.csv`) contains 32 representative sample postings across IT domains. In a full production deployment, this corpus should be continuously refreshed with live job market feeds (e.g. Naukri / LinkedIn APIs).
3. **Taxonomy Horizon**:
   - The core skill taxonomy is rooted in O*NET. While aliases and concept mappings resolve many newer frameworks (e.g., PyTorch, Hugging Face, Kubernetes), cutting-edge tools released very recently may be marked as unrecognized until added to the alias dictionary.
4. **Offline Explanations**:
   - The offline explainer is template-driven and deterministic. While guaranteed to be hallucination-free and grounded, it lacks the stylistic variety and fluency of a state-of-the-art hosted LLM.

---

## 4. Demo Script (5 Minutes)

1. **Upload a Resume**:
   - Select `samples/sample_resume_ml.pdf` (or `sample_resume_web.docx`).
   - Observe the detected candidate details (Aarav Sharma, CGPA: 8.6) and mapped skills (Python, SQL, scikit-learn, TensorFlow, etc.).
2. **Run Recommendations**:
   - Click **Recommend careers**.
   - Observe the Top 3 career matches with Match %, GCN score, GMF score, and India demand badge.
3. **Inspect Career Breakdown**:
   - Expand Career #1 (Data Scientists) to examine:
     - Core-stack coverage and possessed skills.
     - Core technologies to learn next.
     - Skill Gap Table with status (`Possessed`, `Unknown - needs verification`, or `Missing`) and priority.
     - 5-Phase Learning Roadmap scaled to selected study hours.
     - Knowledge-Graph path subgraph.
     - RAG job market evidence snippets.
     - Grounded AI explanation with verified 30-day action plan.
4. **Adjust Hyperparameters**:
   - Move the **Fusion weight α** slider in the sidebar (0.0 = pure GMF, 1.0 = pure GCN).
   - Move the **Skill-demand reweighting β** slider to see India posting frequency adjustments.
   - Adjust the **Study hours per week** slider to see the roadmap phase lengths recalculate.
5. **Download Report**:
   - Click **Download PDF Report** to export the complete assessment formatted via ReportLab.

---

## 5. Architectural Documentation

For full architectural diagrams, UML use-case, class, and sequence diagrams, refer to [docs/architecture.md](docs/architecture.md).
