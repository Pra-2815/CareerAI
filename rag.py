"""
rag.py - Retrieval module of the RAG pipeline.

Documents : data/job_postings.csv  (SAMPLE corpus - replace/extend with real Naukri / LinkedIn
            exports using the same columns; the index is rebuilt automatically at start-up)
Embedding : two interchangeable back-ends
              "tfidf"  - scikit-learn TF-IDF (default: instant, offline, never fails)
              "minilm" - sentence-transformers all-MiniLM-L6-v2 (needs requirements-full.txt and
                         internet on first run to download the model; falls back to tfidf on error)
Store     : in-memory vector index (NumPy cosine k-NN).  For ~30-3000 documents this is exact and
            as fast as a vector DB; swap in ChromaDB/FAISS when the corpus grows.

The retriever is NOT trained - it only indexes documents and ranks them by similarity to a query
built from the recommended career + the student's matched and missing skills.
"""

import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
POSTINGS_CSV = os.path.join(DATA_DIR, "job_postings.csv")

_INDEX_CACHE = {}


def load_postings(path: str = POSTINGS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    for col in ("career", "title", "company_type", "location", "skills", "description", "source"):
        if col not in df.columns:
            df[col] = ""
    if "id" not in df.columns:
        df["id"] = [f"JP{i + 1:03d}" for i in range(len(df))]
    return df


def _doc_text(r) -> str:
    return (f"{r['title']} ({r['career']}). Skills: {r['skills']}. "
            f"{r['description']} Location: {r['location']}.")


def minilm_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        return False


class JobIndex:
    def __init__(self, backend: str = "tfidf"):
        self.df = load_postings()
        self.docs = [_doc_text(r) for _, r in self.df.iterrows()]
        self.backend = "tfidf"
        self.note = ""
        self._vec = None
        self._model = None

        if backend == "minilm":
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer("all-MiniLM-L6-v2")
                emb = self._model.encode(self.docs, normalize_embeddings=True)
                self.matrix = np.asarray(emb, dtype=float)
                self.backend = "minilm"
            except Exception as e:                       # offline / not installed / download failed
                self.note = f"MiniLM unavailable ({type(e).__name__}); using TF-IDF."
                self._model = None

        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                        token_pattern=r"(?u)[A-Za-z0-9][A-Za-z0-9\+#\.]*[A-Za-z0-9\+#]|[A-Za-z0-9]")
            m = self._vec.fit_transform(self.docs)
            self.matrix = m.toarray()
            norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
            self.matrix = np.divide(self.matrix, norms, out=np.zeros_like(self.matrix), where=norms > 0)

    @property
    def label(self) -> str:
        return ("MiniLM sentence embeddings" if self.backend == "minilm" else "TF-IDF vectors") + \
               f" - {len(self.docs)} sample postings"

    def _embed_query(self, q: str) -> np.ndarray:
        if self.backend == "minilm":
            return np.asarray(self._model.encode([q], normalize_embeddings=True)[0], dtype=float)
        v = self._vec.transform([q]).toarray()[0]
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def search(self, query: str, top_k: int = 3):
        """Return the top_k most similar postings as dicts (with cosine similarity score)."""
        q = self._embed_query(query)
        if not np.any(q):
            return []
        sims = self.matrix @ q
        order = np.argsort(-sims)[:top_k]
        out = []
        for i in order:
            r = self.df.iloc[i]
            out.append({"id": r["id"], "title": r["title"], "career": r["career"],
                        "company_type": r["company_type"], "location": r["location"],
                        "skills": r["skills"], "description": r["description"],
                        "source": r["source"], "score": float(sims[i])})
        return out


def get_index(backend: str = "tfidf") -> JobIndex:
    """Build once per backend per process."""
    if backend == "minilm" and not minilm_available():
        backend = "tfidf"
    if backend not in _INDEX_CACHE:
        _INDEX_CACHE[backend] = JobIndex(backend)
    return _INDEX_CACHE[backend]


def retrieve_for_career(career: str, matched_names, gap_names, top_k: int = 3, backend: str = "tfidf"):
    """RAG retrieval: the recommended career (+ the student's matched and missing skills) is the
    query; returns the most relevant job-market snippets used as evidence for the LLM."""
    idx = get_index(backend)
    query = f"{career}. " + " ".join(list(matched_names)[:6] + list(gap_names)[:6])
    return idx.search(query, top_k=top_k), idx


if __name__ == "__main__":
    for c in ["Data Scientists", "Information Security Analysts", "Web Developers"]:
        hits, idx = retrieve_for_career(c, [], [], top_k=2)
        print(c, "->", [(h["title"], round(h["score"], 2)) for h in hits])
    print(idx.label)
