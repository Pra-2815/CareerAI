"""
evaluation/evaluate_retrieval.py
================================
Evaluate Recall@K (and Precision@K, MRR) of the RAG retrieval module on a
labelled query-document benchmark built from data/job_postings.csv and saved
in evaluation/retrieval_labels.csv.
"""

import argparse
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import rag

DEFAULT_LABELS_PATH = HERE / "evaluation" / "retrieval_labels.csv"


def evaluate_retrieval(
    labels_path: Path = DEFAULT_LABELS_PATH,
    backend: str = "tfidf",
    k_values: list[int] = None,
) -> dict:
    """
    Compute Recall@K, Precision@K, and MRR for the given retrieval backend
    against labelled query-document benchmark.
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labelled retrieval dataset not found at {labels_path}")

    df_labels = pd.read_csv(labels_path).fillna("")
    if df_labels.empty:
        raise ValueError(f"Labelled dataset at {labels_path} is empty.")

    idx = rag.get_index(backend)
    max_k = max(k_values)

    query_results = []
    k_recalls = {k: [] for k in k_values}
    k_precisions = {k: [] for k in k_values}
    mrr_list = []

    print("\n" + "=" * 80)
    print(f"RAG RETRIEVAL EVALUATION ({idx.label})")
    print(f"Benchmark File: {labels_path} ({len(df_labels)} queries)")
    print("=" * 80)

    for _, row in df_labels.iterrows():
        qid = str(row["query_id"]).strip()
        query = str(row["query"]).strip()
        career = str(row.get("career", "")).strip()
        relevant_ids = [doc_id.strip() for doc_id in str(row["relevant_doc_ids"]).split(";") if doc_id.strip()]
        rel_set = set(relevant_ids)

        if not rel_set:
            continue

        hits = idx.search(query, top_k=max_k)
        retrieved_ids = [h["id"] for h in hits]

        # Calculate Reciprocal Rank
        rr = 0.0
        for rank_idx, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in rel_set:
                rr = 1.0 / rank_idx
                break
        mrr_list.append(rr)

        q_metrics = {"query_id": qid, "career": career, "query": query, "relevant": list(rel_set), "rr": rr}

        for k in k_values:
            top_k_ids = retrieved_ids[:k]
            matched = set(top_k_ids) & rel_set
            recall = len(matched) / len(rel_set)
            precision = len(matched) / k
            k_recalls[k].append(recall)
            k_precisions[k].append(precision)
            q_metrics[f"recall@{k}"] = round(recall, 4)
            q_metrics[f"precision@{k}"] = round(precision, 4)

        query_results.append(q_metrics)

    # Aggregate metrics
    mean_recalls = {k: float(np.mean(k_recalls[k])) for k in k_values}
    mean_precisions = {k: float(np.mean(k_precisions[k])) for k in k_values}
    mean_mrr = float(np.mean(mrr_list))

    print(f"{'QID':<5} | {'Career':<28} | {'Recall@1':<9} | {'Recall@3':<9} | {'Recall@5':<9} | {'MRR':<6}")
    print("-" * 80)
    for q in query_results:
        print(
            f"{q['query_id']:<5} | {q['career'][:28]:<28} | "
            f"{q.get('recall@1', 0.0):<9.2%} | {q.get('recall@3', 0.0):<9.2%} | "
            f"{q.get('recall@5', 0.0):<9.2%} | {q['rr']:<6.2f}"
        )

    print("=" * 80)
    print("AGGREGATE BENCHMARK RESULTS:")
    for k in k_values:
        print(f"  Recall@{k:<2}   : {mean_recalls[k]:.4f} ({mean_recalls[k]:.1%})  |  Precision@{k:<2}: {mean_precisions[k]:.4f}")
    print(f"  MRR         : {mean_mrr:.4f}")
    print("=" * 80 + "\n")

    return {
        "backend": backend,
        "n_queries": len(df_labels),
        "recall_at_k": {f"recall@{k}": round(v, 4) for k, v in mean_recalls.items()},
        "precision_at_k": {f"precision@{k}": round(v, 4) for k, v in mean_precisions.items()},
        "mrr": round(mean_mrr, 4),
        "details": query_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval module against query-document labels.")
    parser.add_argument("--labels", type=str, default=str(DEFAULT_LABELS_PATH), help="Path to retrieval labels CSV")
    parser.add_argument("--backend", type=str, default="tfidf", choices=["tfidf", "minilm", "chroma"], help="Retrieval backend")
    args = parser.parse_args()

    evaluate_retrieval(labels_path=Path(args.labels), backend=args.backend)
