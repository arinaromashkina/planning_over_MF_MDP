"""Verify server input/factor manifests and independent solver checks."""
import json
from pathlib import Path
import shutil
import numpy as np
import scipy.sparse as sp
from shared import ROOT, CONDITIONS, prepared, factor_path, sha, sources, write_json


def read(path):
    return json.loads(path.read_text())


def main():
    report = ROOT / "research/remaining_benchmarks"
    report.mkdir(parents=True, exist_ok=True)
    reused = ROOT / "outputs/reused"
    reused.mkdir(exist_ok=True)
    inputs, factors, numerical, configs = {}, {}, [], 0
    for condition in CONDITIONS:
        data = prepared(condition)
        manifest = read(data / "manifest.json")
        for name, digest in manifest.items():
            assert sha(data / name) == digest, (condition, name)
        inputs[condition] = dict(manifest_sha256=sha(data / "manifest.json"),
                                 n_files=len(manifest), metadata=read(data / "metadata.json"))
        train = sp.load_npz(data / "train.npz")
        cold = np.flatnonzero(np.asarray(train.getnnz(axis=0)).ravel() == 0)
        del train
        selection = read(ROOT / "outputs/training" / (condition + "_selection.json"))
        fits = [Path(c["path"]) for c in selection["candidates"]]
        fits += [factor_path(condition, seed).parent for seed in (1, 2)]
        for path in fits:
            cfg = read(path / "config.json")
            configs += 1
            assert cfg["input_manifest_sha256"] == sha(data / "manifest.json")
            for name, digest in read(path / "manifest.json").items():
                assert sha(path / name) == digest, (path, name)
            factor = path / "best_factors.npy"
            V = np.load(factor, mmap_mode="r")
            assert np.isfinite(V).all()
            maximum = float(np.abs(V[cold]).max()) if len(cold) else 0.
            assert maximum < 1e-12
            factors[str(factor)] = dict(sha256=sha(factor), shape=list(V.shape),
                                       cold_items=len(cold), max_cold_factor=maximum)
            for row in read(path / "curve.json"):
                if "item_normal_equation_residual" not in row:
                    continue
                residual = row["item_normal_equation_residual"]["max"]
                error = abs(row["independent_loss"] - row["loss"])
                assert residual < .002 and error < max(1e-6, .003 * abs(row["loss"]))
                numerical.append(dict(job=path.name, epoch=row["epoch"], max_residual=residual,
                                      relative_loss_discrepancy=error / abs(row["loss"])))
            if path.parent != ROOT / "outputs/training":
                # Preserve the old manifest, but do not duplicate large factor files.
                destination = reused / path.name
                destination.mkdir(exist_ok=True)
                for source in path.rglob("*"):
                    if source.is_file() and source.suffix in (".json", ".jsonl"):
                        target = destination / source.relative_to(path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
        for path in (ROOT / "outputs/evaluation").glob(condition + "_*/config.json"):
            cfg = read(path)
            configs += 1
            assert cfg["input_manifest_sha256"] == sha(data / "manifest.json")
            assert cfg["factor_sha256"] == sha(factor_path(condition, cfg["seed"]))
    assert configs == 60 and len(factors) == 36 and len(inputs) == 6
    write_json(report / "input_audit.json", dict(configs=configs, inputs=inputs, factors=factors, numerical_checks=numerical))
    write_json(report / "source_snapshot.json", sources())
    print("Verified", configs, "configs,", len(inputs), "inputs,", len(factors), "factor files", flush=True)


if __name__ == "__main__":
    main()
