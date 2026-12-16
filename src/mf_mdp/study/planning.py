"""Study optimistic MCTS and explicit outcome transitions."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from .ials import Confidence, FactorSpace, State, Pair
from .metrics import stable_rank


@dataclass(frozen=True)
class OutcomeState:
    mf: State
    shown: frozenset[int] = frozenset()


def outcome_step(space: FactorSpace, state: OutcomeState, item: int, outcome: str,
                 confidence: Confidence = Confidence(), beta: float = 1.) -> OutcomeState:
    if item in state.shown:
        raise ValueError("Repeated exposure is masked in this episode")
    old = state.mf.pairs.get(item, Pair(state.mf.background, 0))
    if outcome == "accept":
        pair = confidence.positive(old)
    elif outcome == "pass":
        pair = old
    elif outcome == "dislike":
        if beta < 0: raise ValueError("Negative confidence increment")
        pair = Pair(old.c + beta, 0.)
    else:
        raise ValueError("Unknown outcome")
    mf = state.mf if pair == old else space.commit(state.mf, space.preview(state.mf, item, pair))
    return OutcomeState(mf, state.shown | {item})


@dataclass
class Node:
    state: OutcomeState
    visits: int = 0
    actions: list[int] | None = None
    rewards: dict[int, float] = field(default_factory=dict)
    counts: dict[int, int] = field(default_factory=dict)
    totals: dict[int, float] = field(default_factory=dict)
    children: dict[int, "Node"] = field(default_factory=dict)


def optimistic_mcts(space: FactorSpace, state: State, pool: np.ndarray,
                    config: Confidence = Confidence(), k: int = 10,
                    depth: int = 3, paths: int = 128, width: int = 20,
                    gamma: float = .95, eta: float = .1) -> tuple[list[int], dict]:
    """PlanK-study: ordinary UCT, pre-action R1, zero terminal leaf, root_topK.

    Every expanded root action receives a visit. The budget counts complete
    paths; transitions and state/action evaluations are reported separately.
    """
    if depth < 1 or paths < 1 or width < 1:
        raise ValueError("Positive depth, paths and width required")
    root = Node(OutcomeState(state)); counters = {"transitions": 0, "state_action_scores": 0, "paths": paths}
    def expand(node, root_node=False):
        candidates = np.array([int(i) for i in pool if int(i) not in node.state.shown], int)
        values = space.score_many(node.state.mf, candidates, config)
        scores = values["cos"] + eta / (1 + abs(values["self_shift"]))
        counters["state_action_scores"] += len(candidates)
        node.actions = stable_rank(candidates, scores, min(width, paths) if root_node else width)
        all_rewards = dict(zip(candidates.tolist(), scores.tolist()))
        node.rewards = {a: all_rewards[a] for a in node.actions}
        node.counts = {a: 0 for a in node.actions}; node.totals = {a: 0. for a in node.actions}
    expand(root, True)
    for _ in range(paths):
        node = root; trace = []
        for t in range(depth):
            if node.actions is None: expand(node)
            if not node.actions: break
            unvisited = [a for a in node.actions if node.counts[a] == 0]
            if unvisited: action = unvisited[0]
            else:
                action = max(node.actions, key=lambda a: (node.totals[a] / node.counts[a] +
                    math.sqrt(math.log(1 + node.visits) / (1 + node.counts[a])), -a))
            trace.append((node, action, node.rewards[action]))
            if t + 1 < depth:
                if action not in node.children:
                    node.children[action] = Node(outcome_step(space, node.state, action, "accept", config))
                    counters["transitions"] += 1
                node = node.children[action]
        G = 0.
        for node, action, reward in reversed(trace):
            G = reward + gamma * G
            node.visits += 1; node.counts[action] += 1; node.totals[action] += G
    actions = np.array(root.actions, int)
    values = np.array([root.totals[a] / root.counts[a] for a in actions])
    result = stable_rank(actions, values, k)
    counters["root_visits"] = root.counts
    return result, counters
