# CareerAI — Explainable Career Recommendation (Knowledge Graph + RAG + LLM)

MGIT · Dept. of IT · Batch IT-26-01 · M. Pranuthi & T. Navadeep

## Run it (2 minutes)

**Windows:** double-click `run_windows.bat`
(or in a terminal inside this folder:)

```
python -m pip install -r requirements.txt
python selftest.py
python -m streamlit run app.py
```

Opens at http://localhost:8501. **No API key and no internet are needed** — the app runs fully
offline. Use `python -m streamlit` (not just `streamlit`) so it works even if `streamlit` is not on PATH.

`python selftest.py` checks every module and prints PASS/FAIL — run it before the demo.

## Demo script (5 minutes)

1. **Upload a resume** → `samples/sample_resume_ml.pdf` (or `sample_resume_web.docx`). Show the detected skills and the
   "How your skills map onto the Knowledge Graph" box (e.g. *Machine Learning* → TensorFlow, PyTorch…).
2. Click **Recommend careers** → top-3 with match %, skill similarity, graph affinity, India demand.
3. Open #1 → **core-stack coverage**, **skills to learn**, the **knowledge-graph path** diagram,
   **retrieved job evidence (RAG)**, and the **AI counsellor** text.
4. Move the **India demand weight** slider in the sidebar (0 → 0.5) and click again → ranking shifts: this is the *India re-weighting*.
5. Try *Enter manually* with a security profile (Kali Linux, Wireshark, Metasploit) → Information Security Analysts.

## Optional: real LLM

Sidebar → *Explanation engine* → **Gemini** or **Claude**, paste an API key (or set `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`).
Gemini key (free): https://aistudio.google.com/app/apikey. If the key/network/model fails, the app silently falls back
to the offline explainer and says so under the text. Gemini model names change often — edit `GEMINI_MODELS` in `llm.py`
or set `GEMINI_MODEL`.

Optional MiniLM embeddings for RAG: `pip install -r requirements-full.txt`, then tick the sidebar checkbox.

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit UI |
| `kg.py` | Knowledge graph loader, skill normaliser (aliases, concepts), core stack, skill gap, graph diagram |
| `recommender.py` | Ranking = skill similarity + GCN-style graph propagation + India demand prior |
| `rag.py` | Retrieval over job postings (TF-IDF default, MiniLM optional) |
| `llm.py` | Gemini / Claude / offline explanation |
| `resume_parser.py` | PDF/DOCX/TXT → name, CGPA, experience, skills |
| `selftest.py` | Pre-demo health check |
| `data/kg_edges.csv`, `data/occupations.csv` | Knowledge graph (rebuilt from your O*NET files by `tools/build_kg_data.py`) |
| `data/job_postings.csv` | **Sample** job postings for RAG — replace with real Naukri/LinkedIn data |
| `neo4j_loader.py` | Optional: load the KG into Neo4j |

## What changed vs the earlier prototype

- Skills like *Python/SQL/Git* did not exist in the old graph (it held only O*NET skill *categories*), so matching was
  meaningless and the manual tab crashed on its default values. The KG now includes the concrete O*NET technologies
  (Python, Docker, TensorFlow…) with Hot/In-Demand flags and importance weights.
- Results no longer vanish when any widget changes (stored in `session_state`).
- `gemini-1.5-flash` (old model) is retired; the LLM layer now tries current models and always falls back offline.
- Forced light theme (the old CSS was unreadable in dark mode); ChromaDB replaced by an in-memory vector index.

## Honest prototype limits (say these before your guide asks)

- **GCN + GMF are not trained yet.** The prototype uses the same graph structure with parameter-free normalised message passing
  and an India-demand prior where GMF will go.
- **India demand values are manual estimates**, and **job postings are a sample corpus** — both are labelled as such in the UI.
- The graph is O*NET-based, so very new tools (FastAPI, Flutter…) are reported as "not in the graph".
- The ranking was sanity-checked on 17 hand-written student profiles (top-3 hit 17/17, top-1 14/17); it is not a formal evaluation.
