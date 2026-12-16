"""Independent dense-catalog audit, including 1,000 sequential replacements."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from mf_mdp.study.ials import FactorSpace, Pair
from common import write_json, code_hashes, environment, complete_manifest


def reference(V, lam, pairs):
    c, p = np.ones(len(V)), np.zeros(len(V))
    for i, pair in pairs.items():
        c[i], p[i] = pair.c, pair.p
    A = V.T @ (c[:, None] * V) + lam * np.eye(V.shape[1])
    b = V.T @ (c * p)
    return A, b, np.linalg.solve(A, np.eye(len(A))), np.linalg.solve(A, b)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", required=True)
    args = parser.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); rows = []; drift = []
    for seed in [17, 41, 97]:
        rng = np.random.default_rng(seed)
        for d in [1, 2, 8, 32, 64]:
            for trial in range(100):
                V = rng.normal(size=(d + 8, d)) / np.sqrt(d)
                space = FactorSpace(V, 1.)
                pairs = {0: Pair(5, 1), 1: Pair(7, 0)}
                state = space.initialize(pairs)
                changes = [(2, Pair(1, 1)), (3, Pair(5, 1)), (0, Pair(9, 1)),
                           (1, Pair(3, 1)), (0, Pair(1, 0)), (3, Pair(5, 0)), (4, Pair(1, 0))]
                for case, (item, new) in enumerate(changes):
                    preview = space.preview(state, item, new)
                    child = space.commit(state, preview)
                    pairs[item] = new
                    A, b, P, u = reference(V, 1., pairs)
                    errP = float(np.max(abs(child.P - P))); erru = float(np.max(abs(child.u - u)))
                    shift_error = abs(preview.self_shift - (u - state.u) @ V[item])
                    passed = np.allclose(child.P, P, atol=1e-10, rtol=1e-8) and np.allclose(child.u, u, atol=1e-10, rtol=1e-8)
                    rows.append(dict(seed=seed, dim=d, trial=trial, case=case, condition=float(np.linalg.cond(A)),
                                     P_abs=errP, u_abs=erru, shift_abs=shift_error,
                                     inverse_residual=float(np.linalg.norm(A @ child.P - np.eye(d))),
                                     solve_residual=float(np.linalg.norm(A @ child.u - b) / (np.linalg.norm(A) * np.linalg.norm(child.u) + np.linalg.norm(b) + 1e-16)),
                                     passed=bool(passed)))
                    state = child
        for regime, lam in [("regular", 1.), ("ill_conditioned", 1e-7)]:
            V = rng.normal(size=(48, 16))
            if regime == "ill_conditioned":
                V[:, 1:] = V[:, :1] + rng.normal(0, 1e-5, (48, 15))
            space = FactorSpace(V, lam); pairs = {}; state = space.initialize(pairs)
            rebuilds = 0
            for step in range(1, 1001):
                item = int(rng.integers(len(V))); new = Pair(float(rng.choice([1, 3, 17, 1000])), float(rng.integers(2)))
                state = space.commit(state, space.preview(state, item, new)); pairs[item] = new
                rebuilds += int(state.rebuild_reason is not None)
                if step % 10 == 0:
                    A, b, P, u = reference(V, lam, pairs)
                    drift.append(dict(seed=seed, regime=regime, step=step, condition=float(np.linalg.cond(A)),
                                      P_abs=float(np.max(abs(state.P-P))), u_abs=float(np.max(abs(state.u-u))),
                                      residual=float(np.linalg.norm(A@state.P-np.eye(16))), rebuild=state.rebuild_reason, rebuilds=rebuilds))
    frame = pd.DataFrame(rows); frame.to_parquet(out / "numerical_errors.parquet", index=False)
    pd.DataFrame(drift).to_csv(out / "drift.csv", index=False)
    result = {"passed": bool(frame.passed.all()), "checked_replacements": len(frame),
              "max_P_abs": float(frame.P_abs.max()), "max_u_abs": float(frame.u_abs.max()),
              "max_shift_abs": float(frame.shift_abs.max()), "max_condition_regular": float(frame.condition.max()),
              "atol": 1e-10, "rtol": 1e-8, "dtype": "float64",
              "stress_note": "Ill-conditioned drift is reported separately, not covered by regular tolerances"}
    write_json(out / "checks.json", result)
    complete_manifest(out, {"owner": "A04", "evidence": "KERNEL", "code": code_hashes(),
                            "environment": environment(), "wall_seconds": time.monotonic()-started})
    print(result)
    if not result["passed"]:
        raise AssertionError("Regular-case tolerance exceeded")


if __name__ == "__main__":
    main()
