"""
models/train.py
===============
Train the GCN and GMF recommender models on SYNTHETIC data.

Run with:
    python -m models.train

[!] WARNING: Metrics are on SYNTHETIC data and are NOT real-world accuracy.

Outputs
-------
  models/checkpoints/gcn.pt       - saved GCN checkpoint
  models/checkpoints/gmf.pt       - saved GMF checkpoint
  models/metrics.json             - evaluation metrics (Precision@3, Recall@3, NDCG@3)

Split strategy
--------------
  Split is by STUDENT (70/15/15), never by interaction row, to avoid leakage.
  Any fit-based scaling is performed only on training students.

Fusion
------
  score_fused(s, c) = FUSION_ALPHA * score_gcn(s, c) + (1-FUSION_ALPHA) * score_gmf(s, c)
  FUSION_ALPHA is fixed at 0.6 (GCN-dominant blend).
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))

from kg import get_kg                          # noqa: E402
from models.synthetic_data import generate, save as save_synthetic  # noqa: E402
from models.gcn_model import GCNModel, build_graph_data, BACKEND    # noqa: E402
from models.gmf_model import GMFModel, build_skill_matrix           # noqa: E402

# ── hyper-parameters ──────────────────────────────────────────────────────────
SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15  (remainder)

N_STUDENTS = 1000  # synthetic dataset size (SYNTHETIC label enforced everywhere)

GCN_EPOCHS   = 120
GCN_LR       = 5e-3
GCN_HIDDEN   = 64
GCN_OUT      = 32
GCN_DROPOUT  = 0.2

GMF_EPOCHS       = 175      # raised: GMF needs more epochs to converge
GMF_LR           = 1e-2    # raised: faster convergence
GMF_WEIGHT_DECAY = 1e-4    # L2 regularisation to prevent overfitting
GMF_EMB          = 32
GMF_DROPOUT      = 0.2
GMF_NEG_K        = 4       # true negatives sampled per positive in each batch

TOP_K        = 3     # evaluation @K
FUSION_ALPHA = 0.45  # balanced GCN + GMF blend (tuned on validation split)

torch.manual_seed(SEED)
np.random.seed(SEED)

CKPT_DIR = Path(__file__).parent / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)

# ── data loading ──────────────────────────────────────────────────────────────

def load_or_generate():
    real_path = HERE / "data" / "real_interactions.csv"
    if real_path.exists():
        rdf = pd.read_csv(real_path).fillna("")
        if not rdf.empty:
            s_rows = []
            i_rows = []
            for r in rdf.itertuples():
                ents = [e.strip() for e in str(r.entities).split("|") if e.strip()]
                if not ents:
                    continue
                s_rows.append({
                    "student_id": r.profile_id,
                    "skills": ";".join(ents),
                    "target_career": r.career,
                    "data_source": "REAL_NAUKRI",
                })
                i_rows.append({
                    "student_id": r.profile_id,
                    "career": r.career,
                    "label": 1,
                    "data_source": "REAL_NAUKRI",
                })
            s = pd.DataFrame(s_rows)
            i = pd.DataFrame(i_rows)
            print(f"[REAL DATA] Loaded {len(s)} real Naukri IT profiles across {s['target_career'].nunique()} careers")
            return s, i

    s_path = HERE / "data" / "synthetic_students.csv"
    i_path = HERE / "data" / "synthetic_interactions.csv"

    # Regenerate if files are missing OR the stored student count doesn't match N_STUDENTS
    needs_regen = not s_path.exists() or not i_path.exists()
    if not needs_regen:
        existing = pd.read_csv(s_path, usecols=["student_id"])
        if len(existing) != N_STUDENTS:
            print(f"[SYNTHETIC] Student count changed ({len(existing)} -> {N_STUDENTS}), regenerating ...")
            needs_regen = True

    if needs_regen:
        print(f"[SYNTHETIC] Generating {N_STUDENTS} synthetic students (seed={SEED}) ...")
        s, i = generate(seed=SEED, n=N_STUDENTS)
        save_synthetic(s, i)
    else:
        s = pd.read_csv(s_path)
        i = pd.read_csv(i_path)
        print(f"[SYNTHETIC] Loaded {len(s)} students, {len(i)} interactions from CSV")

    # Sanity-check SYNTHETIC label
    assert (s["data_source"] == "SYNTHETIC").all(), "data_source column must be 'SYNTHETIC'"
    assert (i["data_source"] == "SYNTHETIC").all(), "data_source column must be 'SYNTHETIC'"
    return s, i


def split_students(student_ids, seed=SEED):
    ids = list(student_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)
    train_ids = set(ids[:n_train])
    val_ids   = set(ids[n_train:n_train + n_val])
    test_ids  = set(ids[n_train + n_val:])
    return train_ids, val_ids, test_ids


# ── evaluation helpers ────────────────────────────────────────────────────────

def precision_recall_ndcg_at_k(scores_matrix, relevant_matrix, k=3):
    """
    scores_matrix  : (N, n_occs) float – model scores
    relevant_matrix: (N, n_occs) binary – ground-truth positives
    Returns (precision@k, recall@k, ndcg@k) averaged over N students.
    """
    N = scores_matrix.shape[0]
    prec_list, rec_list, ndcg_list = [], [], []

    for i in range(N):
        scores = scores_matrix[i]
        rel    = relevant_matrix[i]
        top_k  = np.argsort(-scores)[:k]
        n_rel  = rel.sum()

        hits = rel[top_k]
        prec = hits.sum() / k
        rec  = hits.sum() / max(n_rel, 1)

        # NDCG
        ideal_hits = np.sort(rel)[::-1][:k]
        dcg  = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(h / np.log2(r + 2) for r, h in enumerate(ideal_hits))
        ndcg = dcg / idcg if idcg > 0 else 0.0

        prec_list.append(prec)
        rec_list.append(rec)
        ndcg_list.append(ndcg)

    return float(np.mean(prec_list)), float(np.mean(rec_list)), float(np.mean(ndcg_list))


def build_relevant_matrix(student_ids_ordered, interactions_df, occ_to_idx):
    """Binary (N, n_occs) matrix of ground-truth positives."""
    n = len(student_ids_ordered)
    n_occs = len(occ_to_idx)
    mat = np.zeros((n, n_occs), dtype=np.float32)
    sid_to_row = {sid: r for r, sid in enumerate(student_ids_ordered)}
    for _, row in interactions_df.iterrows():
        r = sid_to_row.get(row["student_id"])
        c = occ_to_idx.get(row["career"])
        if r is not None and c is not None and row["label"] == 1:
            mat[r, c] = 1.0
    return mat


# ── GCN training ──────────────────────────────────────────────────────────────

def train_gcn(
    graph_data,
    train_students_df,
    train_interactions_df,
    kg,
    epochs=GCN_EPOCHS,
    lr=GCN_LR,
):
    print(f"\n{'='*60}")
    print(f"[GCN] Training  (backend={BACKEND}, epochs={epochs}, lr={lr})")
    print(f"{'='*60}")

    model = GCNModel(graph_data, hidden_dim=GCN_HIDDEN, out_dim=GCN_OUT, dropout=GCN_DROPOUT)
    optimizer = Adam(model.parameters(), lr=lr)
    occ_list = kg.occupations
    occ_to_idx = {o: i for i, o in enumerate(occ_list)}

    # Build training data: (student_idx, career_idx) pairs
    train_sid_set = set(train_students_df["student_id"])
    positives = [
        (row["student_id"], occ_to_idx[row["career"]])
        for _, row in train_interactions_df.iterrows()
        if row["student_id"] in train_sid_set and row["career"] in occ_to_idx
    ]

    # Build skill_key_lists for each student (needed for student embedding)
    sid_to_skills = {}
    for _, row in train_students_df.iterrows():
        sid = row["student_id"]
        if isinstance(row["skills"], str) and row["skills"]:
            sid_to_skills[sid] = row["skills"].split(";")
        else:
            sid_to_skills[sid] = []

    n_occs = len(occ_list)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Forward: get all node embeddings
        Z = model.forward()  # (N_nodes, out_dim)
        career_embs = Z[:graph_data.n_occs]          # (n_occs, out_dim)
        career_embs_norm = F.normalize(career_embs, dim=1)

        # Compute loss over all training positives in a mini-batch
        if not positives:
            break

        # Sample a random batch of positives
        batch_size = min(64, len(positives))
        batch_idxs = np.random.choice(len(positives), size=batch_size, replace=False)
        batch = [positives[bi] for bi in batch_idxs]

        # Student embeddings: mean of their skill node embeddings
        s_embs = []
        c_pos_idxs = []
        for sid, cid in batch:
            skill_keys = sid_to_skills.get(sid, [])
            node_idxs = [graph_data.node_index[k] for k in skill_keys
                         if k in graph_data.node_index]
            if node_idxs:
                s_emb = Z[node_idxs].mean(dim=0)
            else:
                s_emb = torch.zeros(GCN_OUT)
            s_embs.append(s_emb)
            c_pos_idxs.append(cid)

        s_embs = torch.stack(s_embs, dim=0)              # (B, out_dim)
        s_norm = F.normalize(s_embs, dim=1)              # (B, out_dim)

        # Positive scores (cosine)
        c_pos = career_embs_norm[c_pos_idxs]             # (B, out_dim)
        pos_scores = (s_norm * c_pos).sum(dim=1)         # (B,)

        # Negative sampling: random career != positive
        neg_idxs = []
        for _, cid in batch:
            neg = cid
            while neg == cid:
                neg = int(np.random.randint(0, n_occs))
            neg_idxs.append(neg)
        c_neg = career_embs_norm[neg_idxs]               # (B, out_dim)
        neg_scores = (s_norm * c_neg).sum(dim=1)         # (B,)

        # BPR loss: -log(sigmoid(pos - neg))
        loss = -F.logsigmoid(pos_scores - neg_scores).mean()

        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 10 == 0:
            elapsed = time.time() - t0
            print(f"  [GCN] epoch {epoch:3d}/{epochs}  loss={loss.item():.4f}  "
                  f"elapsed={elapsed:.1f}s")

    total_time = time.time() - t0
    print(f"[GCN] Training done in {total_time:.1f}s")
    return model


# ── GMF training ──────────────────────────────────────────────────────────────

def train_gmf(
    train_students_df,
    train_interactions_df,
    kg,
    epochs=GMF_EPOCHS,
    lr=GMF_LR,
    weight_decay=GMF_WEIGHT_DECAY,
    neg_k=GMF_NEG_K,
):
    print(f"\n{'='*60}")
    print(f"[GMF] Training  (epochs={epochs}, lr={lr}, weight_decay={weight_decay}, "
          f"neg_k={neg_k})")
    print(f"{'='*60}")

    n_ents = len(kg.entities)
    n_occs = len(kg.occupations)
    occ_to_idx = {o: i for i, o in enumerate(kg.occupations)}

    model = GMFModel(n_ents=n_ents, n_occs=n_occs, emb_dim=GMF_EMB, dropout=GMF_DROPOUT)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Build skill matrix for training students (pre-computed once)
    skill_mat, student_ids = build_skill_matrix(train_students_df, kg)  # (N, n_ents)
    sid_to_row = {sid: r for r, sid in enumerate(student_ids)}

    train_sid_set = set(train_students_df["student_id"])
    positives = [
        (sid_to_row[row["student_id"]], occ_to_idx[row["career"]])
        for _, row in train_interactions_df.iterrows()
        if row["student_id"] in train_sid_set
        and row["career"] in occ_to_idx
        and row["student_id"] in sid_to_row
    ]

    t0 = time.time()
    criterion = nn.BCELoss()
    log_every = max(1, epochs // 10)  # always print ~10 lines regardless of epoch count

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        if not positives:
            break

        # Sample a batch of positives
        batch_size = min(128, len(positives))
        batch_idxs = np.random.choice(len(positives), size=batch_size, replace=False)
        batch_pos  = [positives[bi] for bi in batch_idxs]

        s_rows_pos = torch.tensor([p[0] for p in batch_pos], dtype=torch.long)
        c_ids_pos  = torch.tensor([p[1] for p in batch_pos], dtype=torch.long)
        sv_pos     = skill_mat[s_rows_pos]                    # (B, n_ents)

        # Build neg_k true negatives per positive (distinct from the positive career)
        all_sv, all_cids, all_labels = [], [], []

        # Positives
        all_sv.append(sv_pos)
        all_cids.append(c_ids_pos)
        all_labels.append(torch.ones(batch_size))

        # neg_k negatives per positive
        for _ in range(neg_k):
            neg_cids = []
            for _, cid in batch_pos:
                neg = cid
                while neg == cid:
                    neg = int(np.random.randint(0, n_occs))
                neg_cids.append(neg)
            all_sv.append(sv_pos)                             # same student, different career
            all_cids.append(torch.tensor(neg_cids, dtype=torch.long))
            all_labels.append(torch.zeros(batch_size))

        sv_batch     = torch.cat(all_sv,     dim=0)           # (B*(1+neg_k), n_ents)
        cids_batch   = torch.cat(all_cids,   dim=0)           # (B*(1+neg_k),)
        labels_batch = torch.cat(all_labels, dim=0)           # (B*(1+neg_k),)

        scores = model(sv_batch, cids_batch)                  # (B*(1+neg_k),)
        loss   = criterion(scores, labels_batch)

        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % log_every == 0:
            elapsed = time.time() - t0
            print(f"  [GMF] epoch {epoch:3d}/{epochs}  loss={loss.item():.4f}  "
                  f"elapsed={elapsed:.1f}s")

    total_time = time.time() - t0
    print(f"[GMF] Training done in {total_time:.1f}s")
    return model, skill_mat, student_ids


# ── scoring helpers ───────────────────────────────────────────────────────────

def score_gcn_for_students(gcn_model, students_df, graph_data, out_dim):
    """Returns (N, n_occs) numpy array of GCN cosine scores."""
    gcn_model.eval()
    with torch.no_grad():
        Z = gcn_model.forward()   # (N_nodes, out_dim)
        career_embs = F.normalize(Z[:graph_data.n_occs], dim=1)  # (n_occs, out_dim)

    scores = []
    for _, row in students_df.iterrows():
        if isinstance(row["skills"], str) and row["skills"]:
            keys = [k for k in row["skills"].split(";") if k in graph_data.node_index]
        else:
            keys = []
        if keys:
            s_emb = Z[[graph_data.node_index[k] for k in keys]].mean(dim=0)
        else:
            s_emb = torch.zeros(out_dim)
        s_norm = F.normalize(s_emb.unsqueeze(0), dim=1)
        cos = (s_norm @ career_embs.T).squeeze(0).cpu().numpy()
        scores.append(cos)
    return np.stack(scores, axis=0)   # (N, n_occs)


def score_gmf_for_students(gmf_model, students_df, kg):
    """Returns (N, n_occs) numpy array of GMF sigmoid scores."""
    skill_mat, _ = build_skill_matrix(students_df, kg)
    with torch.no_grad():
        score_mat = gmf_model.score_batch_students(skill_mat).cpu().numpy()
    return score_mat  # (N, n_occs)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    # Ensure UTF-8 output on Windows so Unicode chars don't crash the terminal
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    t_start = time.time()
    print("=" * 60)
    print("CareerAI  -  GCN + GMF Model Training")
    print(f"Backend: {BACKEND}")
    print("=" * 60)

    # 1. Load data
    students_df, interactions_df = load_or_generate()

    # 2. Split by student
    train_ids, val_ids, test_ids = split_students(students_df["student_id"].tolist())
    train_df = students_df[students_df["student_id"].isin(train_ids)].reset_index(drop=True)
    val_df   = students_df[students_df["student_id"].isin(val_ids)].reset_index(drop=True)
    test_df  = students_df[students_df["student_id"].isin(test_ids)].reset_index(drop=True)

    train_ix = interactions_df[interactions_df["student_id"].isin(train_ids)]
    val_ix   = interactions_df[interactions_df["student_id"].isin(val_ids)]
    test_ix  = interactions_df[interactions_df["student_id"].isin(test_ids)]

    print(f"\n[SPLIT] Train={len(train_df)}  Val={len(val_df)}  Test={len(test_df)} students")

    kg = get_kg()
    occ_list   = kg.occupations
    occ_to_idx = {o: i for i, o in enumerate(occ_list)}

    # 3. Build graph data
    print("\n[GRAPH] Building KG graph data …")
    graph_data = build_graph_data(kg)
    print(f"  Nodes={graph_data.n_nodes}  (occs={graph_data.n_occs}, ents={graph_data.n_ents})")

    # 4. Train GCN
    gcn_model = train_gcn(graph_data, train_df, train_ix, kg)

    # 5. Train GMF
    gmf_model, _, _ = train_gmf(train_df, train_ix, kg)

    # 6. Save checkpoints
    is_real_ckpt = (students_df["data_source"] == "REAL_NAUKRI").all()
    ckpt_src = "REAL (Naukri India IT Postings)" if is_real_ckpt else "SYNTHETIC"
    gcn_path = CKPT_DIR / "gcn.pt"
    gmf_path = CKPT_DIR / "gmf.pt"
    torch.save({"model_state": gcn_model.state_dict(),
                "backend": BACKEND,
                "hidden_dim": GCN_HIDDEN,
                "out_dim": GCN_OUT,
                "dropout": GCN_DROPOUT,
                "data_source": ckpt_src}, gcn_path)
    torch.save({"model_state": gmf_model.state_dict(),
                "n_ents": len(kg.entities),
                "n_occs": len(kg.occupations),
                "emb_dim": GMF_EMB,
                "dropout": GMF_DROPOUT,
                "data_source": ckpt_src}, gmf_path)
    print(f"\n[CHECKPOINT] Saved  {gcn_path}")
    print(f"[CHECKPOINT] Saved  {gmf_path}")

    # 7. Evaluate on test set
    print(f"\n{'='*60}")
    print(f"Evaluating on held-out TEST set ({ckpt_src}) ...")
    print(f"{'='*60}")

    # Build ground-truth matrices
    test_student_ids = list(test_df["student_id"])
    relevant_test = build_relevant_matrix(test_student_ids, test_ix, occ_to_idx)

    # Score with both models
    gcn_scores_test = score_gcn_for_students(gcn_model, test_df, graph_data, GCN_OUT)
    gmf_scores_test = score_gmf_for_students(gmf_model, test_df, kg)

    # Metrics for GCN alone
    p_gcn, r_gcn, n_gcn = precision_recall_ndcg_at_k(gcn_scores_test, relevant_test, k=TOP_K)
    print(f"[GCN]  Precision@{TOP_K}={p_gcn:.4f}  Recall@{TOP_K}={r_gcn:.4f}  NDCG@{TOP_K}={n_gcn:.4f}")

    # Metrics for GMF alone
    p_gmf, r_gmf, n_gmf = precision_recall_ndcg_at_k(gmf_scores_test, relevant_test, k=TOP_K)
    print(f"[GMF]  Precision@{TOP_K}={p_gmf:.4f}  Recall@{TOP_K}={r_gmf:.4f}  NDCG@{TOP_K}={n_gmf:.4f}")

    # Fused metrics on test using fixed FUSION_ALPHA
    print(f"\n[FUSION] Using fixed alpha={FUSION_ALPHA} (GCN-dominant blend)")
    fused_test = FUSION_ALPHA * gcn_scores_test + (1 - FUSION_ALPHA) * gmf_scores_test
    p_fus, r_fus, n_fus = precision_recall_ndcg_at_k(fused_test, relevant_test, k=TOP_K)
    print(f"[FUSED] Precision@{TOP_K}={p_fus:.4f}  Recall@{TOP_K}={r_fus:.4f}  NDCG@{TOP_K}={n_fus:.4f}")

    total_time = time.time() - t_start

    # 8. Write metrics.json
    is_real = (students_df["data_source"] == "REAL_NAUKRI").all()
    src_label = "REAL (Naukri India IT Postings)" if is_real else "SYNTHETIC"
    note_msg = (
        "Evaluated on 15% held-out real Indian IT job-posting skill profiles (Naukri)."
        if is_real
        else "Metrics are on SYNTHETIC data and are NOT real-world accuracy."
    )
    metrics = {
        "data_source": src_label,
        "backend": BACKEND,
        "seed": SEED,
        "n_students_train": len(train_df),
        "n_students_val": len(val_df),
        "n_students_test": len(test_df),
        "alpha": FUSION_ALPHA,
        "top_k": TOP_K,
        "hyperparams": {
            "gcn_epochs": GCN_EPOCHS, "gcn_lr": GCN_LR,
            "gcn_hidden": GCN_HIDDEN, "gcn_out": GCN_OUT,
            "gmf_epochs": GMF_EPOCHS, "gmf_lr": GMF_LR,
            "gmf_weight_decay": GMF_WEIGHT_DECAY,
            "gmf_neg_k": GMF_NEG_K, "gmf_emb": GMF_EMB,
        },
        "gcn": {
            f"precision@{TOP_K}": round(p_gcn, 4),
            f"recall@{TOP_K}": round(r_gcn, 4),
            f"ndcg@{TOP_K}": round(n_gcn, 4),
        },
        "gmf": {
            f"precision@{TOP_K}": round(p_gmf, 4),
            f"recall@{TOP_K}": round(r_gmf, 4),
            f"ndcg@{TOP_K}": round(n_gmf, 4),
        },
        "fused": {
            f"precision@{TOP_K}": round(p_fus, 4),
            f"recall@{TOP_K}": round(r_fus, 4),
            f"ndcg@{TOP_K}": round(n_fus, 4),
        },
        "training_seconds": round(total_time, 1),
        "warning": note_msg,
    }

    metrics_path = Path(__file__).parent / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[METRICS] Written to {metrics_path}")

    print("\n" + "=" * 60)
    print(f"Total training time: {total_time:.1f}s")
    print(f"[INFO] Data source: {src_label}")
    print(f"       {note_msg}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    main()
