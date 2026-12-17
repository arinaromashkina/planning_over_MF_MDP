"""Wait for MF validation, freeze planners, then test seeds0/1/2 without tuning."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import sha, write_json


def main():
    out = ROOT / "outputs/planning_20261217"
    out.mkdir(parents=True, exist_ok=False)
    training = ROOT / "outputs/training_20261217"
    jobs = [(d, p) for d in ("ML-1M", "KuaiRec") for p in ("LLN", "GTS")]
    write_json(out / "registered_grid.json", {"conditions": jobs, "seeds": [0, 1, 2],
        "valid_users": 100, "test_users": 200, "cohort_seed": 20261217,
        "sources": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        "selection_rule": "validation only; select strongest static and strongest tree on same factors before test"})
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))
    gpu_lock = threading.Lock()

    def run(command, name):
        start = time.monotonic()
        print("START", name, flush=True)
        with (out / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        record = {"job": name, "exit_code": code, "elapsed_s": time.monotonic() - start}
        write_json(out / f"{name}.exit.json", record)
        print("END", record, flush=True)
        if code:
            raise RuntimeError(name)

    def condition(job):
        dataset, protocol = job
        prefix = f"{dataset}_{protocol}"
        expected = [training / f"{prefix}_profile{j}.exit.json" for j in range(9 if dataset == "ML-1M" else 8)]
        while not all(p.exists() for p in expected):
            time.sleep(10)
        assert all(json.loads(p.read_text())["exit_code"] == 0 for p in expected), prefix
        select = out / f"{prefix}_selection"
        run([sys.executable, str(Path(__file__).with_name("evaluate.py")), "--dataset", dataset,
             "--protocol", protocol, "--output", str(select)], select.name)
        chosen = json.loads((select / "selection.json").read_text())["mf"]
        for seed in range(3):
            factors = Path(chosen["path"]) / "best_factors.npy"
            if seed:
                # The training queue owns the GPU until it is complete.
                while not (training / "exit_code").exists():
                    time.sleep(10)
                with gpu_lock:
                    fit = out / f"{prefix}_fit_seed{seed}"
                    run([sys.executable, str(Path(__file__).with_name("train.py")), "--dataset", dataset,
                        "--protocol", protocol, "--profile", str(chosen["profile"]), "--seed", str(seed),
                        "--epochs", str(chosen["epoch"]), "--fit-only", "--output", str(fit)], fit.name)
                    factors = fit / "best_factors.npy"
            destination = out / f"{prefix}_test_seed{seed}"
            run([sys.executable, str(Path(__file__).with_name("evaluate.py")), "--dataset", dataset,
                "--protocol", protocol, "--selection", str(select), "--factor-file", str(factors),
                "--seed", str(seed), "--output", str(destination)], destination.name)
        return prefix

    completed, errors = [], []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for future in as_completed([executor.submit(condition, job) for job in jobs]):
            try:
                completed.append(future.result())
            except Exception as exc:
                errors.append(str(exc))
    write_json(out / "queue.json", {"completed": completed, "errors": errors})
    code = int(bool(errors) or len(completed) != 4)
    (out / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
