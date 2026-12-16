"""Shared IO, provenance and adapters for executing the supplied archive."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def sha(path: str | Path) -> str:
    result = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def archive_import(directory: str | Path):
    directory = Path(directory).resolve()
    expected = json.loads((ROOT / "research/archive_comparison/archive_source_hashes.json").read_text())
    for relative, digest in expected.items():
        if sha(directory / relative) != digest:
            raise ValueError(f"Archive source modified: {relative}")
    sys.path.insert(0, str(directory))
    module = importlib.import_module("mctsals")
    if Path(module.__file__).resolve().parent != directory / "mctsals":
        raise ValueError("Wrong archive import path")
    if module.index._HAS_FAISS:
        module.index.faiss.omp_set_num_threads(1)
    return module


def environment() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow", "faiss-cpu", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "packages": packages}


def source_hashes() -> dict[str, str]:
    files = list(Path(__file__).parent.glob("*.py"))
    files += [ROOT / "src/mf_mdp/reproduction.py", ROOT / "src/mf_mdp/mdp.py",
              ROOT / "src/mf_mdp/study/metrics.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def finish_manifest(out: Path) -> None:
    write_json(out / "manifest.json", {p.name: sha(p) for p in out.iterdir()
                                      if p.is_file() and p.name != "manifest.json"})


class RestrictedArchiveIndex:
    """Keep the original FAISS search; translate a fixed action pool to global IDs."""
    def __init__(self, original_index, V: np.ndarray, pool: np.ndarray):
        self.pool = np.asarray(pool, dtype=np.int64)
        self.local_ids = {int(item): j for j, item in enumerate(self.pool)}
        self.inner = original_index(V[self.pool])
        self.backend = self.inner.backend

    def search(self, query: np.ndarray, k: int, exclude=None) -> list[int]:
        excluded = {self.local_ids[int(i)] for i in (exclude or ()) if int(i) in self.local_ids}
        return [int(self.pool[j]) for j in self.inner.search(query, k, excluded)]


def paper_state(V: np.ndarray, history: np.ndarray, alpha: float, lam: float,
                gram: np.ndarray):
    """Article eq.2 with count r_ui, matching the archive's counted CSR training."""
    from mf_mdp.mdp import MFState
    items, counts = np.unique(history, return_counts=True)
    H = V[items]
    A = gram + lam * np.eye(V.shape[1]) + (H.T * (alpha * counts)) @ H
    b = H.T @ (1 + alpha * counts)
    P = np.linalg.inv(A)
    return MFState(P, P @ b, tuple(int(i) for i in items))


def select_users(users: np.ndarray, limit: int, seed: int = 20261216) -> np.ndarray:
    if len(users) == 0:
        raise ValueError("No eligible evaluation users")
    return np.sort(np.random.default_rng(seed).choice(users, min(limit, len(users)), replace=False))
