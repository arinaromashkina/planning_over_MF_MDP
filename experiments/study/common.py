"""Artifact and provenance helpers for study-v1."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def code_hashes() -> dict[str, str]:
    files = sorted(Path("src/mf_mdp/study").glob("*.py")) + sorted(Path("experiments/study").glob("*.py"))
    return {str(p): sha(p) for p in files}


def environment() -> dict:
    return {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "executable": sys.executable}


def complete_manifest(out: Path, manifest: dict) -> None:
    manifest["status"] = "completed"
    manifest["outputs"] = [{"path": str(p.relative_to(out)), "bytes": p.stat().st_size,
                            "sha256": sha(p)} for p in sorted(out.rglob("*"))
                           if p.is_file() and p.name != "manifest.json"]
    write_json(out / "manifest.json", manifest)
