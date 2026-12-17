"""Accelerated ALS with explicit confidence semantics and archive initialization."""
from __future__ import annotations

import ctypes
from pathlib import Path
import sysconfig

import numpy as np
import scipy.sparse as sp


def load_cuda() -> bool:
    site = Path(sysconfig.get_paths()["purelib"])
    for name in ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13", "libcurand.so.10"):
        paths = list((site / "nvidia").rglob(name))
        if paths:
            ctypes.CDLL(str(paths[0]), mode=ctypes.RTLD_GLOBAL)
    import implicit.gpu
    return implicit.gpu.HAS_CUDA


def confidences(train: sp.csr_matrix, alpha: float) -> sp.csr_matrix:
    result = train.astype(np.float32, copy=True)
    result.data = 1 + alpha * result.data
    return result


def make_model(shape, dim: int, alpha: float, reg: float, seed: int,
               gpu: bool, cg_steps: int = 64):
    """The library receives full c_ui, so its own multiplier must stay at one."""
    rng = np.random.default_rng(seed)
    U = .01 * rng.standard_normal((shape[0], dim))
    V = .01 * rng.standard_normal((shape[1], dim))
    if gpu:
        assert load_cuda(), "CUDA backend unavailable"
        import implicit.gpu
        from implicit.gpu.als import AlternatingLeastSquares
        model = AlternatingLeastSquares(factors=dim, regularization=reg, alpha=1.,
            iterations=1, dtype=np.float32, calculate_training_loss=True)
        model.cg_steps = cg_steps
        model.user_factors = implicit.gpu.Matrix(U.astype(np.float32))
        model.item_factors = implicit.gpu.Matrix(V.astype(np.float32))
    else:
        from implicit.cpu.als import AlternatingLeastSquares
        model = AlternatingLeastSquares(factors=dim, regularization=reg, alpha=1.,
            iterations=1, dtype=np.float64, use_cg=False, num_threads=1,
            calculate_training_loss=True)
        model.user_factors, model.item_factors = U, V
    return model


def host_factors(model):
    def host(value):
        return value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)
    return host(model.user_factors), host(model.item_factors)


def solve_users(V: np.ndarray, confidence_rows: sp.csr_matrix, reg: float) -> np.ndarray:
    """Exact float64 Cholesky solves for validation; no stale training user vectors."""
    from implicit.cpu import _als
    V = np.asarray(V, dtype=np.float64, order="C")
    U = np.zeros((confidence_rows.shape[0], V.shape[1]), dtype=np.float64)
    _als.least_squares(confidence_rows.astype(np.float32), U, V, reg, num_threads=1)
    return U


def objective(C: sp.csr_matrix, U: np.ndarray, V: np.ndarray, reg: float) -> float:
    """Independent exact sparse form of weighted SSE + L2; normalized by sum c."""
    U, V = U.astype(np.float64), V.astype(np.float64)
    total = float(np.sum((U.T @ U) * (V.T @ V)))
    for start in range(0, C.shape[0], 1024):
        end = min(start + 1024, C.shape[0])
        a, b = C.indptr[start], C.indptr[end]
        users = np.repeat(np.arange(start, end), np.diff(C.indptr[start:end + 1]))
        for offset in range(0, len(users), 100000):
            sl = slice(a + offset, min(a + offset + 100000, b))
            score = np.einsum("ij,ij->i", U[users[offset:offset + 100000]], V[C.indices[sl]])
            total += float(np.sum(C.data[sl] * (1 - score) ** 2 - score ** 2))
    total += reg * (float(np.sum(U * U)) + float(np.sum(V * V)))
    return total / (C.shape[0] * C.shape[1] + float(C.data.sum(dtype=np.float64)) - C.nnz)


def item_residual(C: sp.csr_matrix, U: np.ndarray, V: np.ndarray, reg: float,
                  sample: int = 64) -> dict:
    """Only the last-updated side should solve its normal equations at checkpoints."""
    transposed = C.T.tocsr()
    active = np.flatnonzero(np.diff(transposed.indptr))
    chosen = np.random.default_rng(20261217).choice(active, min(sample, len(active)), replace=False)
    gram = U.astype(np.float64).T @ U.astype(np.float64) + reg * np.eye(U.shape[1])
    residuals = []
    for item in chosen:
        a, b = transposed.indptr[item:item + 2]
        W = U[transposed.indices[a:b]].astype(np.float64)
        c = transposed.data[a:b].astype(np.float64)
        A = gram + (W.T * (c - 1)) @ W
        rhs = W.T @ c
        residuals.append(float(np.linalg.norm(A @ V[item] - rhs) / max(np.linalg.norm(rhs), 1e-30)))
    return {"n": len(residuals), "median": float(np.median(residuals)),
            "max": max(residuals), "p95": float(np.quantile(residuals, .95))}
