"""Evaluate the saved old MF baseline on the exact new test cohorts; no selection."""
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import finish_manifest, paper_state, sha, write_json
from matched import Prepared, Recorder
from mf_mdp.study.metrics import stable_rank
from train import data_path


def main():
    root = ROOT / "outputs/planning_20261217"
    output = ROOT / "outputs/reference_20261217"
    output.mkdir(parents=True, exist_ok=False)
    for dataset in ("ML-1M", "KuaiRec"):
        for protocol in ("LLN", "GTS"):
            data = Prepared(data_path(dataset, protocol))
            for seed in range(3):
                name = f"{dataset}_{protocol}_test_seed{seed}"
                test = root / name
                assert json.loads((test / "status.json").read_text())["stage"] == "completed"
                cfg = json.loads((test / "config.json").read_text())
                if dataset == "ML-1M":
                    reference = Path(f"/root/work/mf-mdp-archive-v-paper/outputs/matched_20261216/ML-1M_{protocol}_seed{seed}")
                else:
                    reference = Path(f"/root/work/mf-mdp-official-data/outputs/main_20261216/KuaiRec_small_gt2_{protocol}_seed{seed}")
                prior = json.loads((reference / "config.json").read_text())
                assert prior["mf"] == {"factors": 48, "alpha": 40., "reg": .1, "iterations": 10, "seed": seed}
                manifest = json.loads((reference / "manifest.json").read_text())
                assert sha(reference / "factors.npy") == manifest["factors.npy"]
                assert prior["input_manifest_sha256"] == cfg["input_manifest_sha256"]
                V = np.load(reference / "factors.npy")
                gram = V.T @ V
                norms = np.linalg.norm(V, axis=1)
                out = output / name
                out.mkdir()
                write_json(out / "config.json", {"dataset": dataset, "protocol": protocol, "seed": seed,
                    "mf": prior["mf"], "users": cfg["users"], "reference_manifest_sha256": sha(reference / "manifest.json"),
                    "factor_sha256": manifest["factors.npy"], "paired_test_config_sha256": sha(test / "config.json"),
                    "runner_sha256": sha(__file__)})
                recorder = Recorder(out, "test")
                for user in cfg["users"]:
                    history, targets = data.root(user, "test")
                    state = paper_state(V, history, prior["mf"]["alpha"], prior["mf"]["reg"], gram)
                    ids = np.setdiff1d(data.arrays["pool"], state.consumed)
                    for sim in ("dot", "cos"):
                        start = time.perf_counter()
                        dot = V[ids] @ state.u
                        scores = dot if sim == "dot" else dot / np.maximum(norms[ids] * np.linalg.norm(state.u), 1e-30)
                        ranking = stable_rank(ids, scores, 10)
                        recorder.emit(user, "old_static_" + sim, ranking, targets, time.perf_counter() - start)
                recorder.close()
                write_json(out / "status.json", {"stage": "completed"})
                finish_manifest(out)
                print(name, "completed", flush=True)
    (output / "exit_code").write_text("0\n")


if __name__ == "__main__":
    main()
