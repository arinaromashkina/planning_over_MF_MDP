"""H12 E12-0 — train the SASRec action proposer on KuaiRec and export pool logits.

Design: docs/H12_POOL_VS_SEARCH_BUDGET_DESIGN.md sec. 3 (E12-0). Reuses the H3
SASRec implementation (h3-wt/src/mf_mdp/proposal/sasrec.py, torch) and the H6 E5
data pipeline. Sequences are POSITIVE events only (y=1, watch_ratio >= tau_pos) —
the same positives the frozen iALS is trained on and the same choice as H3 on
ML-1M (documented in the design doc).

Two protocols (matching the replay):
- GTS: train window = positives with t < t1 (60% quantile); pool history for user
  = positives with t < t2 (pre-test); early-stop valid = predict the first
  positive in [t1, t2) from the TRAIN-window history (no val-window leakage).
- LLN: prefix = all but the last 100 events; train/valid/pool history = prefix
  positives; early-stop valid = first positive in the tail.

Run with the h3-wt interpreter (torch + MPS):
  cd planning_over_MF_MDP_h6 && ../h3-wt/.venv/bin/python \
      experiments/h12/train_sasrec_kuairec.py --protocol lln
Outputs (outputs/h12/): sasrec_kuairec_{gts,lln}.npz (per-user logits over the
catalog) + sasrec_quality_{gts,lln}.json (Recall@10 of SASRec vs MF static cos on
the same next-item target — the H3 quality table analog).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

H6 = Path(__file__).resolve().parent.parent.parent
H3 = H6.parent / "h3-wt"
sys.path.insert(0, str(H6 / "src"))
sys.path.insert(0, str(H6 / "experiments" / "h6"))

import importlib.util

import numpy as np

import run_kuairec_foldin as e5
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, load_small_matrix
from mf_mdp.mf import train_ials


def _load_h3_sasrec():
    """Load h3-wt's proposal/sasrec.py standalone (it needs only numpy+torch).

    A plain `import mf_mdp.proposal.sasrec` is impossible here: e5 inserts the h6
    src first, and h6's mf_mdp has no proposal module (the lines diverged).
    """
    spec = importlib.util.spec_from_file_location(
        "h3_sasrec", H3 / "src" / "mf_mdp" / "proposal" / "sasrec.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h3_sasrec"] = mod  # dataclass introspection needs sys.modules
    spec.loader.exec_module(mod)
    return mod


_sasrec = _load_h3_sasrec()
SASRec = _sasrec.SASRec
SASRecConfig = _sasrec.SASRecConfig
build_seq_array = _sasrec.build_seq_array
fit_sasrec = _sasrec.fit_sasrec
recall_at_k_from_logits = _sasrec.recall_at_k_from_logits
score_histories = _sasrec.score_histories

MAXLEN = 200
DEVICE = "mps"
LLN_TAIL = 100


def build_histories(users_data, protocol):
    """Per-user (train_seq, pool_hist, valid_target) from positive events only.

    train_seq: history available at fit time (GTS: t < t1; LLN: prefix).
    pool_hist: history available at pool time (GTS: t < t2; LLN: prefix).
    valid_target: first positive of the held-out window (-1 if none).
    """
    t_day_all = np.concatenate([u[0] for u in users_data])
    t1, t2 = e5.split_windows(t_day_all)
    train_seqs, pool_hists, valid_targets = [], [], []
    for t, it, y, wr in users_data:
        pos = y == 1
        if protocol == "gts":
            tr = pos & (t < t1)
            hist = pos & (t < t2)
            va = pos & (t >= t1) & (t < t2)
        else:  # lln
            n = len(t)
            tr = np.zeros(n, dtype=bool)
            hist = np.zeros(n, dtype=bool)
            va = np.zeros(n, dtype=bool)
            if n >= LLN_TAIL + 5:
                tr[:-LLN_TAIL] = pos[:-LLN_TAIL]
                hist = tr
                va[-LLN_TAIL:] = pos[-LLN_TAIL:]
        train_seqs.append(it[tr])
        pool_hists.append(it[hist])
        vt = it[va]
        valid_targets.append(int(vt[0]) if len(vt) else -1)
    return train_seqs, pool_hists, valid_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["gts", "lln"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--users", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    args = ap.parse_args()
    t0 = time.time()

    m = e5.dedup_first(load_small_matrix())
    y = m.labels(TAU_POS, TAU_NEG)
    users_data = e5.build_user_events(m, y)
    if args.users:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(users_data), args.users, replace=False))
        users_data = [users_data[i] for i in keep]
    n_items = m.n_videos
    print(f"users={len(users_data)} items={n_items} protocol={args.protocol}",
          flush=True)

    train_seqs, pool_hists, valid_targets = build_histories(users_data, args.protocol)
    valid_idx = np.array([i for i, vt in enumerate(valid_targets) if vt >= 0])
    print(f"train seqs: mean len {np.mean([len(s) for s in train_seqs]):.0f}; "
          f"valid users {len(valid_idx)} ({time.time()-t0:.0f}s)", flush=True)

    cfg = SASRecConfig(n_items=n_items, dim=64, n_layers=2, n_heads=1,
                       maxlen=MAXLEN, dropout=0.2)
    model = SASRec(cfg)
    train_arr = build_seq_array(train_seqs, n_items, MAXLEN)
    valid_arr = build_seq_array([train_seqs[i] for i in valid_idx], n_items, MAXLEN)
    valid_tgt = np.array([valid_targets[i] for i in valid_idx])

    def valid_fn(mdl):
        logits = score_histories(mdl, valid_arr, device=DEVICE)
        return recall_at_k_from_logits(logits, valid_tgt, 10)

    model, hist = fit_sasrec(model, train_arr, valid_fn, device=DEVICE,
                             max_epochs=args.max_epochs, patience=args.patience,
                             seed=args.seed, verbose=True)
    print(f"SASRec trained: best valid R@10 {hist['best_valid_recall10']:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # pool logits for every user's pool history (the replay-time artifact)
    pool_arr = build_seq_array(pool_hists, n_items, MAXLEN)
    logits = score_histories(model, pool_arr, device=DEVICE)

    # quality control: SASRec vs MF static cos on the same next-item target,
    # both using only train-window information (train_seq histories)
    train_pairs = np.stack([(ui, i) for ui, s in enumerate(train_seqs) for i in s],
                           dtype=np.int64)
    _, V = train_ials(train_pairs, len(users_data), n_items, e5.IALS_CFG,
                      seed=args.seed)
    vnorm = np.linalg.norm(V, axis=1)
    vnorm = np.where(vnorm == 0, 1.0, vnorm)
    A_base = e5.IALS_CFG.lam * np.eye(e5.IALS_CFG.dim) + V.T @ V
    mf_r10 = []
    for i in valid_idx:
        hist_items = train_seqs[i]
        A = A_base.copy()
        b = np.zeros(e5.IALS_CFG.dim)
        for it in hist_items:
            A += e5.IALS_CFG.alpha * np.outer(V[it], V[it])
            b += (1.0 + e5.IALS_CFG.alpha) * V[it]
        u = np.linalg.solve(A, b)
        un = np.linalg.norm(u)
        s = (V @ u) / (vnorm * max(un, 1e-300)) if un > 0 else np.zeros(n_items)
        s[hist_items] = -np.inf
        top10 = set(np.argsort(-s)[:10].tolist())
        mf_r10.append(float(valid_targets[i] in top10))
    quality = {"protocol": args.protocol,
               "sasrec_valid_recall10": hist["best_valid_recall10"],
               "mf_static_cos_valid_recall10": float(np.mean(mf_r10)),
               "n_valid_users": int(len(valid_idx)),
               "train_config": {"dim": 64, "n_layers": 2, "maxlen": MAXLEN,
                                "positives_only": True, "seed": args.seed},
               "history": {"train_loss": hist["train_loss"],
                           "valid_recall10": hist["valid_recall10"]}}

    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h12"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"sasrec_kuairec_{args.protocol}.npz",
                        logits=logits.astype(np.float32),
                        valid_targets=valid_targets)
    (out_dir / f"sasrec_quality_{args.protocol}.json").write_text(
        json.dumps(quality, indent=2))
    print(f"-> {out_dir}/sasrec_kuairec_{args.protocol}.npz + quality json "
          f"({time.time()-t0:.0f}s); SASRec R@10 {hist['best_valid_recall10']:.4f} "
          f"vs MF {quality['mf_static_cos_valid_recall10']:.4f}", flush=True)


if __name__ == "__main__":
    main()
