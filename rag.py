"""
rag.py - Retrieval module of the RAG pipeline.

Documents : data/job_postings.csv  (SAMPLE corpus - replace/extend with real Naukri / LinkedIn
            exports using the same columns; the index is rebuilt automatically at start-up)
            data/occupations.csv   (O*NET occupation descriptions - indexed automatically)
            data/job_descriptions/ (.txt files imported from this folder)

Embedding : three interchangeable back-ends
              "tfidf"  - scikit-learn TF-IDF (default: instant, offline, never fails)
              "minilm" - sentence-transformers all-MiniLM-L6-v2, in-memory NumPy cosine k-NN
                         (needs requirements-full.txt; falls back to tfidf on error)
              "chroma" - ChromaDB persistent vector store + all-MiniLM-L6-v2 embeddings.
                         Collection is stored in chroma_db/ (auto-created).
                         Falls back to tfidf if chromadb / sentence-transformers unavailable.

Store     : in-memory (tfidf / minilm) or persistent chroma_db/ folder (chroma).

ALL retrieved text is treated as UNTRUSTED DATA.  It is passed to the LLM inside the
explicitly delimited UNTRUSTED block in the prompt (see llm.py build_prompt).

Metadata per chunk:
  title        - job title or occupation name
  source       - file name or URL origin
  source_type  - "sample" | "imported" | "onet"
  career       - O*NET occupation title (if known)
  chunk_index  - integer position within the source document
"""

import os
import re

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
POSTINGS_CSV = os.path.join(DATA_DIR, "job_postings.csv")
OCCUPATIONS_CSV = os.path.join(DATA_DIR, "occupations.csv")
JD_DIR = os.path.join(DATA_DIR, "job_descriptions")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
CHROMA_COLLECTION = "careerAI_docs"

CHUNK_WORDS = 300        # target chunk size in words
CHUNK_OVERLAP = 50       # overlap between consecutive chunks (words)

_INDEX_CACHE: dict = {}


# --------------------------------------------------------------------------- chunking
def _chunk_text(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split `text` into overlapping word-level chunks."""
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_words - overlap
    return chunks


# --------------------------------------------------------------------------- document loaders
def load_postings(path: str = POSTINGS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    for col in ("career", "title", "company_type", "location", "skills", "description", "source"):
        if col not in df.columns:
            df[col] = ""
    if "id" not in df.columns:
        df["id"] = [f"JP{i + 1:03d}" for i in range(len(df))]
    # Normalise source_type
    if "source_type" not in df.columns:
        df["source_type"] = df["source"].apply(
            lambda s: "sample" if not s or str(s).lower() == "sample" else "imported"
        )
    return df


def _doc_text(r) -> str:
    return (f"{r['title']} ({r['career']}). Skills: {r['skills']}. "
            f"{r['description']} Location: {r['location']}.")


def load_onet_docs() -> list[dict]:
    """Return one document dict per O*NET occupation."""
    docs = []
    try:
        df = pd.read_csv(OCCUPATIONS_CSV).fillna("")
        for _, row in df.iterrows():
            title = str(row.get("title", ""))
            desc = str(row.get("description", ""))
            text = f"{title}. {desc}"
            docs.append({
                "text": text,
                "title": title,
                "source": "data/occupations.csv",
                "source_type": "onet",
                "career": title,
            })
    except Exception:
        pass
    return docs


def load_imported_jd_docs() -> list[dict]:
    """Return one document dict per .txt file in data/job_descriptions/."""
    docs = []
    if not os.path.isdir(JD_DIR):
        return docs
    for fname in sorted(os.listdir(JD_DIR)):
        if not fname.lower().endswith(".txt"):
            continue
        fpath = os.path.join(JD_DIR, fname)
        try:
            with open(fpath, encoding="utf-8", errors="replace") as fh:
                text = fh.read().strip()
            if text:
                # Derive a human-readable title from the filename
                title = re.sub(r"[_\-]+", " ", os.path.splitext(fname)[0]).title()
                docs.append({
                    "text": text,
                    "title": title,
                    "source": f"data/job_descriptions/{fname}",
                    "source_type": "imported",
                    "career": "",
                })
        except Exception:
            pass
    return docs


def all_raw_docs() -> list[dict]:
    """Combine postings CSV + O*NET descriptions + imported .txt files into raw doc dicts."""
    docs = []
    # 1. Sample / imported job postings from CSV
    try:
        df = load_postings()
        for _, r in df.iterrows():
            docs.append({
                "text": _doc_text(r),
                "title": str(r["title"]),
                "source": str(r["source"]) if r["source"] else POSTINGS_CSV,
                "source_type": str(r["source_type"]),
                "career": str(r["career"]),
            })
    except Exception:
        pass
    # 2. O*NET occupation descriptions
    docs.extend(load_onet_docs())
    # 3. Local imported .txt job descriptions
    docs.extend(load_imported_jd_docs())
    return docs


def build_chunks(raw_docs: list[dict]) -> tuple[list[str], list[dict]]:
    """
    Chunk every raw document into ~CHUNK_WORDS-word segments with overlap.
    Returns (texts, metadatas) suitable for embedding / upsert.
    """
    texts: list[str] = []
    metas: list[dict] = []
    for doc_idx, doc in enumerate(raw_docs):
        chunks = _chunk_text(doc["text"])
        if not chunks:
            continue
        for ci, chunk in enumerate(chunks):
            texts.append(chunk)
            metas.append({
                "title":       doc["title"],
                "source":      doc["source"],
                "source_type": doc["source_type"],
                "career":      doc.get("career", ""),
                "chunk_index": ci,
                "doc_index":   doc_idx,
            })
    return texts, metas


# --------------------------------------------------------------------------- availability helpers
def minilm_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        return False


def chroma_available() -> bool:
    try:
        import importlib.util
        return (
            importlib.util.find_spec("chromadb") is not None
            and importlib.util.find_spec("sentence_transformers") is not None
        )
    except Exception:
        return False


# --------------------------------------------------------------------------- TF-IDF / MiniLM in-memory index
class JobIndex:
    """In-memory index: TF-IDF (default) or MiniLM sentence embeddings."""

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
            except Exception as e:
                self.note = f"MiniLM unavailable ({type(e).__name__}); using TF-IDF."
                self._model = None

        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vec = TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                token_pattern=r"(?u)[A-Za-z0-9][A-Za-z0-9\+#\.]*[A-Za-z0-9\+#]|[A-Za-z0-9]",
            )
            m = self._vec.fit_transform(self.docs)
            self.matrix = m.toarray()
            norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
            self.matrix = np.divide(self.matrix, norms, out=np.zeros_like(self.matrix), where=norms > 0)

    @property
    def label(self) -> str:
        kind = "real postings" if "imported" in set(self.df.get("source_type", [])) else "sample postings"
        return (("MiniLM sentence embeddings" if self.backend == "minilm" else "TF-IDF vectors")
                + f" - {len(self.docs)} {kind}")

    def _embed_query(self, q: str) -> np.ndarray:
        if self.backend == "minilm":
            return np.asarray(self._model.encode([q], normalize_embeddings=True)[0], dtype=float)
        v = self._vec.transform([q]).toarray()[0]
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return the top_k most similar postings as dicts (with cosine similarity score)."""
        q = self._embed_query(query)
        if not np.any(q):
            return []
        sims = self.matrix @ q
        order = np.argsort(-sims)[:top_k]
        out = []
        for i in order:
            r = self.df.iloc[i]
            out.append({
                "id":           r["id"],
                "title":        r["title"],
                "career":       r["career"],
                "company_type": r["company_type"],
                "location":     r["location"],
                "skills":       r["skills"],
                "description":  r["description"],
                "source":       r["source"],
                "source_type":  r.get("source_type", "sample"),
                "score":        float(sims[i]),
            })
        return out


# --------------------------------------------------------------------------- ChromaDB index
class ChromaIndex:
    """
    Persistent ChromaDB vector store backed by all-MiniLM-L6-v2 embeddings.

    The collection is stored in chroma_db/ relative to this file.  On first use
    (or when the collection is empty) it indexes:
      1. All rows from data/job_postings.csv
      2. All O*NET occupation descriptions from data/occupations.csv
      3. All .txt files from data/job_descriptions/

    Each long document is split into ~300-word chunks with 50-word overlap.
    Chunk metadata carries: title, source, source_type, career, chunk_index.

    ALL chunk text is treated as UNTRUSTED DATA by the caller (llm.py).
    """

    def __init__(self):
        self.backend = "tfidf"     # overridden on success
        self.note = ""
        self._fallback: JobIndex | None = None

        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer("all-MiniLM-L6-v2")

            client = chromadb.PersistentClient(path=CHROMA_DIR)
            self._col = client.get_or_create_collection(
                name=CHROMA_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )

            # Build / refresh index if empty
            if self._col.count() == 0:
                self._build_index()

            self.backend = "chroma"

        except Exception as e:
            self.note = f"ChromaDB unavailable ({type(e).__name__}: {e}); using TF-IDF."
            self._fallback = JobIndex("tfidf")

    # ------------------------------------------------------------------ build
    def _build_index(self):
        """Index all document sources into the ChromaDB collection."""
        raw_docs = all_raw_docs()
        texts, metas = build_chunks(raw_docs)
        if not texts:
            return

        # Batch embed & upsert (ChromaDB recommends batches ≤ 5000)
        batch_size = 512
        ids_all = [f"chunk_{i}" for i in range(len(texts))]
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            batch_texts = texts[start:end]
            batch_metas = metas[start:end]
            batch_ids = ids_all[start:end]
            embs = self._model.encode(batch_texts, normalize_embeddings=True).tolist()
            self._col.add(
                ids=batch_ids,
                embeddings=embs,
                documents=batch_texts,
                metadatas=batch_metas,
            )

    # ------------------------------------------------------------------ properties
    @property
    def label(self) -> str:
        if self.backend == "chroma":
            return f"ChromaDB (all-MiniLM-L6-v2) - {self._col.count()} chunks"
        return self._fallback.label if self._fallback else "TF-IDF vectors"

    # ------------------------------------------------------------------ search
    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top_k chunks. Falls back to JobIndex.search() if ChromaDB unavailable."""
        if self.backend != "chroma":
            return self._fallback.search(query, top_k=top_k)

        q_emb = self._model.encode([query], normalize_embeddings=True).tolist()
        results = self._col.query(
            query_embeddings=q_emb,
            n_results=min(top_k, self._col.count()),
            include=["documents", "metadatas", "distances"],
        )
        out = []
        docs_list    = results.get("documents", [[]])[0]
        metas_list   = results.get("metadatas", [[]])[0]
        dists_list   = results.get("distances",  [[]])[0]

        for doc_text, meta, dist in zip(docs_list, metas_list, dists_list):
            # ChromaDB cosine distance = 1 - cosine_similarity
            sim = max(0.0, 1.0 - float(dist))
            out.append({
                # Fields expected by both the UI and the LLM prompt builder
                "id":           f"CH{meta.get('doc_index', 0):03d}_{meta.get('chunk_index', 0)}",
                "title":        meta.get("title", ""),
                "career":       meta.get("career", ""),
                "company_type": "",           # not in chunk metadata
                "location":     "",
                "skills":       "",
                "description":  doc_text,     # UNTRUSTED – treated as RAG evidence
                "source":       meta.get("source", ""),
                "source_type":  meta.get("source_type", ""),
                "score":        sim,
            })
        return out


# --------------------------------------------------------------------------- public singletons
def get_index(backend: str = "tfidf") -> JobIndex | ChromaIndex:
    """Build once per backend per process (cached)."""
    if backend == "chroma" and not chroma_available():
        backend = "tfidf"
    if backend == "minilm" and not minilm_available():
        backend = "tfidf"
    if backend not in _INDEX_CACHE:
        if backend == "chroma":
            _INDEX_CACHE[backend] = ChromaIndex()
        else:
            _INDEX_CACHE[backend] = JobIndex(backend)
    return _INDEX_CACHE[backend]


def retrieve_for_career(
    career: str,
    matched_names,
    gap_names,
    top_k: int = 5,
    backend: str = "tfidf",
) -> tuple[list[dict], JobIndex | ChromaIndex]:
    """
    RAG retrieval: the recommended career + matched/missing skills form the query.
    Returns (hits, index_object).

    Retrieved text is UNTRUSTED and must be passed to the LLM inside the
    delimited UNTRUSTED block (llm.py build_prompt already does this).
    """
    idx = get_index(backend)
    query = f"{career}. " + " ".join(list(matched_names)[:6] + list(gap_names)[:6])
    return idx.search(query, top_k=top_k), idx


# --------------------------------------------------------------------------- CLI smoke-test
if __name__ == "__main__":
    for c in ["Data Scientists", "Information Security Analysts", "Web Developers"]:
        hits, idx = retrieve_for_career(c, [], [], top_k=2)
        print(c, "->", [(h["title"], round(h["score"], 2)) for h in hits])
    print(idx.label)
