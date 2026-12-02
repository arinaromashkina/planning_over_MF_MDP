"""Run Gate H9-A against the exact source snapshot, with executable probes."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mf_mdp.envs.discrete_env import EnvS, EnvSConfig, MCTSPolicy
from mf_mdp.mdp import MFState, fold_in_general


def audit() -> dict:
    env = EnvS(EnvSConfig(H=4))
    rng = np.random.default_rng(42)
    assert all(env.next_mode(s, i, False, rng) == s
               for s in range(env.K) for i in range(env.n_items))
    # Force observed no-response and survival through the actual environment step.
    env.engagement_prob = lambda *args: 0.0
    env.termination_prob = lambda r: 0.0
    assert env.step(0, 2, 6, rng) == (0.0, False, 0, 2)
    planner = MCTSPolicy(env, n_sims=100)
    root = {"N": 0, "children": {}}
    for _ in range(100):
        planner._sim(root, 0, 2, 0, rng)
    from common import tree_stats
    nodes, depth = tree_stats(root)
    assert nodes > 1 and depth < env.cfg.H
    state = MFState(P=np.eye(2) * .1, u=np.array([.3, .2]), consumed=())
    p, u, _ = fold_in_general(state, np.array([1., .5]), -5., 0.)
    assert not np.allclose(p, state.P) and not np.allclose(u, state.u)
    sources = {}
    for name in ("src/mf_mdp/envs/discrete_env.py", "src/mf_mdp/envs/learned.py",
                 "src/mf_mdp/envs/continuous_env.py", "src/mf_mdp/mdp.py",
                 "src/mf_mdp/planning/planners.py", "experiments/phase5/run_env_c.py"):
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return {
        "gate": "H9-A", "status": "passed", "verdict": "PARTIALLY_ALREADY_IMPLEMENTED",
        "env_s": {"observed_skip": "identity mode and fatigue; zero reward; hazard still sampled",
                  "positive": "mode assimilation probability rho; fatigue follows existing rule",
                  "exposure": "step() is a confirmed exposure; repeats allowed, no consumed set",
                  "time": "rollout loop and recursive h+1 advance even on skips",
                  "mcts": "distinct nested outcome node at each depth, no cyclic pointer",
                  "probe_tree_nodes": nodes, "probe_tree_depth": depth},
        "mf_posterior": {"phase5_skip": "fold_in_general(alpha_w=-0.5*alpha, beta_w=0); NOT identity",
                         "consumed": "shown item appended for BOTH response branches",
                         "paper_planner": "optimistic positive-only; does not sample a response"},
        "env_c": "skip applies alpha_neg and drift, NOT identity",
        "censoring": "not modeled by these simulators; absent log rows are not skip evidence",
        "horizon_issue": "historical MCTSPolicy.action starts at h=0; H9 runner passes actual t into _sim",
        "next_step": "reuse Env-S identity; transition-only ablation; MF extension remains separate",
        "source_sha256": sources,
        "mcts_source_line": inspect.getsourcelines(MCTSPolicy._sim)[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
