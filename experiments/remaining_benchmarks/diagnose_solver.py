"""Numerical-only probe of the failed YAMBDA128 fit; no test evaluation."""
import numpy as np
import scipy.sparse as sp
from shared import ROOT, prepared, write_json
from backend import confidences, make_model, host_factors


def main():
    train = sp.load_npz(prepared("YAMBDA_LLN") / "train.npz")
    C = confidences(train, 5.)
    transposed = C.T.tocsr()
    active = np.flatnonzero(np.diff(transposed.indptr))
    chosen = np.random.default_rng(20261217).choice(active, 64, replace=False)
    report = []
    for steps in (64, 128):
        model = make_model(train.shape, 128, 5., 10., 0, True, steps)
        model.iterations = 10
        model.fit(C, show_progress=False)
        U, V = host_factors(model)
        gram = U.astype(np.float64).T @ U.astype(np.float64) + 10 * np.eye(128)
        rows = []
        for item in chosen:
            a, b = transposed.indptr[item:item + 2]
            W = U[transposed.indices[a:b]].astype(np.float64)
            c = transposed.data[a:b].astype(np.float64)
            A = gram + (W.T * (c - 1)) @ W
            rhs = W.T @ c
            residual = np.linalg.norm(A @ V[item] - rhs)
            exact = np.linalg.solve(A, rhs)
            rows.append(dict(item=int(item), interactions=int(b-a), rhs_norm=float(np.linalg.norm(rhs)),
                absolute_residual=float(residual), relative_residual=float(residual / max(np.linalg.norm(rhs), 1e-30)),
                relative_factor_error=float(np.linalg.norm(V[item]-exact)/max(np.linalg.norm(exact), 1e-30)),
                condition_number=float(np.linalg.cond(A))))
        rows.sort(key=lambda r:r["relative_residual"], reverse=True)
        report.append(dict(cg_steps=steps, worst=rows[:5]))
        print(report[-1], flush=True)
    write_json(ROOT / "outputs/solver_diagnostic.json", report)


if __name__ == "__main__":
    main()
