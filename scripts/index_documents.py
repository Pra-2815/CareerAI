"""
scripts/index_documents.py
==========================
Build (or rebuild) the ChromaDB persistent index for CareerAI's RAG pipeline.

Sources indexed:
  1. data/job_postings.csv    - sample / imported job postings (source_type: sample | imported)
  2. data/occupations.csv     - O*NET occupation descriptions (source_type: onet)
  3. data/job_descriptions/   - local .txt job-description files (source_type: imported)

Documents are split into ~300-word chunks with 50-word overlap.
Each chunk carries metadata: title, source, source_type, career, chunk_index.

Usage:
  python scripts/index_documents.py            # build / update index
  python scripts/index_documents.py --reset    # wipe collection and rebuild from scratch

The index is stored in chroma_db/ (relative to the project root).
Requires: chromadb and sentence-transformers  (pip install -r requirements-full.txt)
"""

import argparse
import os
import sys
import time

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure project root is on sys.path so we can import rag.py regardless of
# where the script is called from.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description="Build the CareerAI ChromaDB index.")
    parser.add_argument("--reset", action="store_true",
                        help="Delete the existing collection and re-index from scratch.")
    args = parser.parse_args()

    # ------------------------------------------------------------------ dependency check
    print("CareerAI - document indexer")
    print("=" * 50)

    try:
        import chromadb                      # noqa: F401
        print("  [OK] chromadb installed")
    except ImportError:
        print("  [X]  chromadb not found. Run: pip install chromadb")
        sys.exit(1)

    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
        print("  [OK] sentence-transformers installed")
    except ImportError:
        print("  [X]  sentence-transformers not found. Run: pip install sentence-transformers")
        sys.exit(1)

    # ------------------------------------------------------------------ import rag helpers
    from rag import (
        CHROMA_COLLECTION,
        CHROMA_DIR,
        POSTINGS_CSV,
        OCCUPATIONS_CSV,
        JD_DIR,
        all_raw_docs,
        build_chunks,
    )

    # ------------------------------------------------------------------ report sources
    print()
    print("Sources:")

    n_postings = 0
    if os.path.exists(POSTINGS_CSV):
        import pandas as pd
        try:
            n_postings = len(pd.read_csv(POSTINGS_CSV))
            print(f"  * {POSTINGS_CSV} ({n_postings} rows)")
        except Exception as e:
            print(f"  * {POSTINGS_CSV} - WARNING: {e}")
    else:
        print(f"  * {POSTINGS_CSV} - NOT FOUND (skipped)")

    n_onet = 0
    if os.path.exists(OCCUPATIONS_CSV):
        import pandas as pd
        try:
            n_onet = len(pd.read_csv(OCCUPATIONS_CSV))
            print(f"  * {OCCUPATIONS_CSV} ({n_onet} O*NET occupations)")
        except Exception as e:
            print(f"  * {OCCUPATIONS_CSV} - WARNING: {e}")
    else:
        print(f"  * {OCCUPATIONS_CSV} - NOT FOUND (skipped)")

    n_txt = 0
    if os.path.isdir(JD_DIR):
        txt_files = [f for f in os.listdir(JD_DIR) if f.lower().endswith(".txt")]
        n_txt = len(txt_files)
        if n_txt:
            for f in txt_files:
                print(f"  * {JD_DIR}/{f} (imported)")
        else:
            print(f"  * {JD_DIR}/ - no .txt files yet (add job descriptions here)")
    else:
        print(f"  * {JD_DIR}/ - directory not found (skipped)")

    print()

    # ------------------------------------------------------------------ ChromaDB setup
    import chromadb
    print(f"ChromaDB store   : {CHROMA_DIR}")
    print(f"Collection name  : {CHROMA_COLLECTION}")

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if args.reset:
        try:
            client.delete_collection(CHROMA_COLLECTION)
            print("  [OK] Existing collection deleted (--reset)")
        except Exception:
            pass

    col = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    existing = col.count()
    print(f"  Chunks already in collection: {existing}")
    if existing > 0 and not args.reset:
        print("  Index is up-to-date. Use --reset to force a full rebuild.")
        print()
        print(f"  Total chunks: {existing}")
        sys.exit(0)

    # ------------------------------------------------------------------ load & chunk
    print()
    print("Loading documents ...")
    t0 = time.time()
    raw_docs = all_raw_docs()
    texts, metas = build_chunks(raw_docs)
    print(f"  {len(raw_docs)} source documents -> {len(texts)} chunks "
          f"(~{sum(len(t.split()) for t in texts):,} words total)  [{time.time()-t0:.1f}s]")

    if not texts:
        print("  Nothing to index. Exiting.")
        sys.exit(0)

    # ------------------------------------------------------------------ embed & upsert
    print()
    print("Embedding with all-MiniLM-L6-v2 ...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    batch_size = 512
    ids_all = [f"chunk_{i}" for i in range(len(texts))]
    t1 = time.time()
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch_texts = texts[start:end]
        batch_metas = metas[start:end]
        batch_ids   = ids_all[start:end]
        embs = model.encode(batch_texts, normalize_embeddings=True).tolist()
        col.upsert(
            ids=batch_ids,
            embeddings=embs,
            documents=batch_texts,
            metadatas=batch_metas,
        )
        pct = end / len(texts) * 100
        print(f"  [{pct:5.1f}%]  {end}/{len(texts)} chunks upserted")

    elapsed = time.time() - t1
    total = col.count()
    print(f"  Done - {total} chunks in collection  [{elapsed:.1f}s]")

    # ------------------------------------------------------------------ summary by source_type
    print()
    print("Source-type breakdown:")
    from collections import Counter
    ct: Counter = Counter(m["source_type"] for m in metas)
    for st, cnt in sorted(ct.items()):
        print(f"  {st:12s}  {cnt} chunks")

    print()
    print("=" * 50)
    print("Index ready. Start the app with:")
    print("  python -m streamlit run app.py")
    print()
    print("The ChromaDB backend is available in the sidebar under")
    print("'RAG retrieval backend -> ChromaDB (persistent)'.")


if __name__ == "__main__":
    main()
