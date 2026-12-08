"""H6 E4 — real-data check on KuaiRand-1K (exposure-labeled logs).

Why this dataset: every log row is a CONFIRMED exposure (src/mf_mdp/data/kuairand.py
documents this); is_click=0 is a valid observed no-response, so the H6 negative-feedback
arms (U2/U3) are well-defined here — the design doc sec. 6.5 precondition. MovieLens has
no exposure labels and cannot run these arms.

Protocol:
- Time-split: train period = standard_1 (4/08-4/21), test period = standard_2 (4/22-5/08)
  (chronological, matches Phase 5 Gate E). Random file (is_rand) is reserved as an
  unbiased one-step check (reported separately).
- Catalog pool: top-5000 pool videos by train clicks (Phase-5 documented restriction).
- iALS item factors are trained ONCE on train-period clicks, FROZEN, shared by all arms
  (positive-only training — the paper's own procedure; arms differ only in the user
  state update during replay).
- Replay: per user, per session (30-min gap rule, documented), events in time order.
  At each test event the arm's state is built from the ONLINE tracker path (O(d^2) per
  event) over the session's history of pool-exposures with y=is_click; we then (a) score
  the event with an MF-feature logistic response model (fit on the train replay, eval on
  the test replay) and (b) rank the clicked video against the pool by cos(u, .) — a
  decision-relevant metric that mirrors the paper's own ranking evaluation.
- Decay is per HOUR of log time (t = time_ms // 3.6e6); lambda = 0.15/h (~4.6h half-life),
  plus a fast-forgetting variant U2 at 0.5/h.

NOTE: logs support no closed-loop true J(π) (no true environment); this stage validates
the update rules on real exposure/response streams through predictive + next-click
ranking metrics only. Verdicts from outputs/h6/planning_results.json are not extended.

Output: outputs/h6/kuairand_feedback.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from array import array
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mf_mdp.data.kuairand import load_log
from mf_mdp.dynamic import DynamicFoldInConfig, DynamicUserTracker, Event
from mf_mdp.mf import IALSConfig, train_ials
from mf_mdp.models.features import FeatureEncoder, features_for
from mf_mdp.models.response import (LogisticResponseModel, brier_score,
                                    expected_calibration_error, log_loss, roc_auc)

MS_PER_HOUR = 3_600_000
POOL_SIZE = 5000
IALS_CFG = IALSConfig(dim=16, alpha=10.0, lam=0.1, n_iter=15)
DECAY_PER_HOUR = 0.15

ARMS = {
    "U0": dict(kind="U0"),
    "U1": dict(kind="U1", decay=DECAY_PER_HOUR),
    "U2": dict(kind="U2", decay=DECAY_PER_HOUR),
    "U2_fast": dict(kind="U2", decay=0.5),
    "U3": dict(kind="U3", decay=DECAY_PER_HOUR, alpha_plus=1.0, alpha_minus=1.0),
}


def load_split():
    log1, umap, vmap = load_log("standard_1")
    log2, _, _ = load_log("standard_2", user_map=umap, video_map=vmap)
    return log1, log2, len(umap), len(vmap)


def top_pool(log, k=POOL_SIZE):
    counts = np.bincount(log.video_idx, minlength=log.n_videos)
    return set(int(i) for i in np.argsort(-counts)[:k])


def events_by_session(log, pool):
    """{(user, session): [(video_idx, is_click, time_ms), ...]} restricted to pool videos."""
    keep = np.isin(log.video_idx, np.fromiter(pool, dtype=np.int64, count=len(pool)))
    order = np.lexsort((log.time_ms, log.user_idx))
    sessions = {}
    for j in order:
        if not keep[j]:
            continue
        key = (int(log.user_idx[j]), int(log.session_id[j]))
        sessions.setdefault(key, []).append((int(log.video_idx[j]), int(log.is_click[j]),
                                             int(log.time_ms[j])))
    return sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-test-events", type=int, default=0, help="0 = all")
    ap.add_argument("--min-session-events", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    log1, log2, n_users, n_videos = load_split()
    pool = top_pool(log1)
    print(f"loaded: {n_users} users, {n_videos} videos, pool={len(pool)} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # iALS on train clicks (positive-only, paper procedure), frozen across arms.
    # Items are pool columns 0..len(pool)-1 (sorted pool order), NOT raw video ids.
    vid2col = {v: c for c, v in enumerate(sorted(pool))}
    train_pos = np.array([(int(log1.user_idx[j]), vid2col[int(log1.video_idx[j])])
                          for j in np.flatnonzero(np.isin(
                              log1.video_idx, np.fromiter(pool, dtype=np.int64, count=len(pool))))],
                         dtype=np.int64)
    _, V = train_ials(train_pos, n_users, len(pool), IALS_CFG, seed=0)
    log_pop = np.log1p(np.bincount(train_pos[:, 1], minlength=len(pool)).astype(float))
    print(f"iALS trained on {len(train_pos)} positives ({time.time()-t0:.0f}s)", flush=True)

    sessions_tr = events_by_session(log1, pool)
    sessions_te = events_by_session(log2, pool)
    print(f"sessions: train={len(sessions_tr)} test={len(sessions_te)} ({time.time()-t0:.0f}s)",
          flush=True)

    def replay(sessions, fit_models=None):
        """Per arm, per event: (features, label, rank-of-clicked). Stores features in
        compact float arrays (millions of events; Python lists of floats would not fit)."""
        X = {a: array("d") for a in ARMS}
        y = {a: array("d") for a in ARMS}
        ranks = {a: [] for a in ARMS}
        for si, (key, evs) in enumerate(sessions.items()):
            if len(evs) < args.min_session_events:
                continue
            trs = {a: DynamicUserTracker(V, IALS_CFG, DynamicFoldInConfig(**kw))
                   for a, kw in ARMS.items()}
            for t, (v, click, tms) in enumerate(evs):
                hour = int(tms // MS_PER_HOUR)
                col = vid2col[v]
                for a, tr in trs.items():
                    st = tr.online_state(hour)
                    X[a].extend(features_for(st, V, col, log_pop))
                    y[a].append(float(click))
                    if click == 1:
                        if np.linalg.norm(st.u) > 0:
                            order = np.argsort(-(V @ st.u))
                            ranks[a].append(int(np.flatnonzero(order == col)[0]))
                        else:
                            ranks[a].append(len(pool) - 1)
                    tr.observe(Event(t=hour, item=col, y=click, exposed=True))
            if args.max_test_events and si % 200 == 0:
                print(f"  replay {si}/{len(sessions)} ({time.time()-t0:.0f}s)", flush=True)
        return X, y, ranks

    print("replaying train...", flush=True)
    Xtr, ytr, _ = replay(sessions_tr)
    print("replaying test...", flush=True)
    Xte, yte, ranks_te = replay(sessions_te)
    print(f"replayed ({time.time()-t0:.0f}s)", flush=True)

    # logistic response model per arm: fit on train replay, eval on test replay
    encoders, out = {}, {"config": {"pool": POOL_SIZE, "ials": vars(IALS_CFG),
                                    "decay_per_hour": DECAY_PER_HOUR, "arms": ARMS,
                                    "min_session_events": args.min_session_events,
                                    "n_train_pos": int(len(train_pos)),
                                    "runtime_s": None},
                         "git": None, "test_metrics": {}, "next_click_rank": {}}
    for a in ARMS:
        enc = FeatureEncoder()
        model = LogisticResponseModel(l2=1e-3, lr=0.5, n_steps=500)
        Xa = np.frombuffer(Xtr[a], dtype=float).reshape(-1, 10)
        ya = np.frombuffer(ytr[a], dtype=float)
        Xv = np.frombuffer(Xte[a], dtype=float).reshape(-1, 10)
        yv = np.frombuffer(yte[a], dtype=float)
        model.fit(enc.fit_transform(Xa), ya)
        p = model.predict_proba(enc.transform(Xv))
        out["test_metrics"][a] = {
            "n": int(len(yv)), "base_rate": float(yv.mean()),
            "log_loss": float(log_loss(yv, p)), "brier": float(brier_score(yv, p)),
            "auc": float(roc_auc(yv, p)), "ece": float(expected_calibration_error(yv, p))}
        rk = np.asarray(ranks_te[a], dtype=float)
        out["next_click_rank"][a] = {
            "n_clicks": int(len(rk)), "median_rank": float(np.median(rk)),
            "mean_rank": float(np.mean(rk)),
            "recall_at_10": float(np.mean(rk < 10)),
            "mrr_at_10": float(np.mean([1.0 / (r + 1.0) if r < 10 else 0.0 for r in rk]))}
        print(f"{a:8s} logloss={out['test_metrics'][a]['log_loss']:.4f} "
              f"auc={out['test_metrics'][a]['auc']:.4f} "
              f"recall@10={out['next_click_rank'][a]['recall_at_10']:.4f} "
              f"medrank={out['next_click_rank'][a]['median_rank']:.0f}", flush=True)

    try:
        root = Path(__file__).resolve().parent.parent.parent
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root).decode().strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root).decode().strip()
        out["git"] = {"commit": commit, "branch": branch}
    except Exception:
        pass
    out["config"]["runtime_s"] = time.time() - t0
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h6"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "kuairand_feedback.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
