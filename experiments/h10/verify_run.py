"""Audit completed H10 artifacts and independently re-evaluate saved policies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.h10.common import World


def verify(run_root: Path) -> dict:
    if (run_root / "exit_code").read_text().strip() != "0":
        raise ValueError("launcher did not exit successfully")
    directory = run_root / "experiment"
    config = json.loads((directory / "config.json").read_text())
    status = json.loads((directory / "status.json").read_text())
    if status["status"] != "completed" or status["completed"] != config["seeds"]:
        raise ValueError("run incomplete")
    for name, expected in config["source_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"launch-source mismatch: {name}")
    methods = {"uct", "uniform", "learned", "budget_blind", "untrained", "oracle", "greedy", "uct_high"}
    count = 0
    all_seeds = []
    for seed in range(config["seeds"]):
        folder = directory / f"seed_{seed}"
        result = json.loads((folder / "results.json").read_text())
        all_seeds.append(result)
        expected = {(w, b) for w in range(config["test_worlds"]) for b in config["budgets"]}
        assert len(result["rows"]) == len(expected)
        assert {(r["world"], r["budget"]) for r in result["rows"]} == expected
        for name in ("learned", "budget_blind"):
            for checkpoint in ("best", "last"):
                with np.load(folder / name / f"{checkpoint}.npz") as model:
                    assert model["weights"].shape == (36,)
                    assert np.isfinite(model["weights"]).all()
                    assert bool(model["budget_conditioned"]) == (name == "learned")
            with np.load(folder / name / "best.npz") as model:
                np.testing.assert_allclose(np.linalg.norm(model["weights"]), result["training"][name]["weight_norm"])
        with np.load(folder / "value.npz") as model:
            assert model["weights"].shape == (30,)
            assert np.isfinite(model["weights"]).all()
        with np.load(folder / "policies.npz") as policies, np.load(folder / "returns.npz") as returns:
            assert len(policies.files) == len(returns.files) == len(expected) * len(methods)
            for row in result["rows"]:
                assert set(row["metrics"]) == methods
                world = World(40000 + row["world"])
                assert row["world_seed"] == world.seed
                oracle, optimal = world.exact()
                for name, metrics in row["metrics"].items():
                    key = f"w{row['world']}_b{row['budget']}_{name}"
                    policy = policies[key]
                    assert policy.shape == (6, 12) and np.all((0 <= policy) & (policy < 10))
                    values = world.exact(policy)[1]
                    np.testing.assert_allclose(values[0].mean(), metrics["exact_J"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(optimal[0].mean() - values[0].mean(), metrics["oracle_regret"], atol=1e-12, rtol=0)
                    assert metrics["oracle_regret"] >= -1e-10
                    assert returns[key].shape == (config["users"],) and np.isfinite(returns[key]).all()
                    np.testing.assert_allclose(returns[key].mean(), metrics["sample_J"], atol=1e-12, rtol=0)
                    if name == "oracle":
                        np.testing.assert_array_equal(policy, oracle)
                    if name in row["search"]:
                        stats = row["search"][name]
                        budget = config["high_budget"] if name == "uct_high" else row["budget"]
                        assert stats["transition_calls_min"] == stats["transition_calls_max"] == budget
                        assert stats["transition_calls_mean"] == budget
                        assert sum(stats["calls_by_depth"]) == 72 * budget
                    count += 1
    from experiments.h10.run_budget_scheduler import aggregate
    summary = json.loads((directory / "results.json").read_text())
    assert aggregate(all_seeds, config) == summary
    return {"verified": True, "seeds": config["seeds"], "worlds_per_seed": config["test_worlds"],
            "budgets": config["budgets"], "policy_tables_recomputed": count,
            "source_files_checked": len(config["source_sha256"]), "verdict": summary["verdict"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_root), indent=2))
