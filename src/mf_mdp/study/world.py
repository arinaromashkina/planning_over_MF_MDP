"""Response, hybrid, and neural world models with pre-outcome inputs only."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from .ials import Confidence, FactorSpace, State, Pair


def features(space: FactorSpace, state: State, item: int, alpha: float = 4.) -> np.ndarray:
    v, u = space.V[item], state.u
    old = state.pairs.get(item, Pair(1., 0.))
    preview = space.preview(state, item, Confidence("C3", alpha).positive(old))
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    cos = float(u @ v / norm) if norm > 0 else 0.
    return np.concatenate([u, v, u * v, [preview.raw_score, cos, float(np.linalg.norm(u) == 0),
                                        preview.leverage, preview.self_shift]])


class Response(nn.Module):
    def __init__(self, feature_dim: int, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, width), nn.ReLU(), nn.Dropout(.1),
                                 nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Hybrid(nn.Module):
    def __init__(self, feature_dim: int, item_dim: int, kind: str = "gru", set_width: int = 128):
        super().__init__(); self.kind = kind
        self.gru = nn.GRU(item_dim + 1, 64, batch_first=True) if kind == "gru" else None
        self.set_encoder = nn.Sequential(nn.Linear(item_dim + 1, set_width), nn.ReLU(), nn.Linear(set_width, 64)) if kind == "set" else None
        self.head = Response(feature_dim + 64)

    def forward(self, x: torch.Tensor, history: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if self.gru is not None:
            packed = pack_padded_sequence(history, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.gru(packed); h = h[0]
        else:
            encoded = self.set_encoder(history)
            mask = torch.arange(history.shape[1], device=x.device)[None, :] < lengths[:, None]
            h = (encoded * mask[..., None]).sum(1) / lengths.clamp(min=1)[:, None]
        h = h * (lengths > 0)[:, None]
        return self.head(torch.cat([x, h], dim=-1))


class NeuralWorld(nn.Module):
    """One root encoding, then learned transitions without analytic fold-in."""
    def __init__(self, item_dim: int, hidden: int = 128, static: bool = False):
        super().__init__(); self.static = static
        size = item_dim + item_dim * (item_dim + 1) // 2
        self.encoder = nn.Sequential(nn.Linear(size, hidden), nn.ReLU())
        self.head = Response(hidden + item_dim)
        self.transition = nn.GRUCell(item_dim + 1, hidden)

    def predict(self, h: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([h, item], dim=-1))

    def step(self, h: torch.Tensor, item: torch.Tensor, outcome: torch.Tensor) -> torch.Tensor:
        return h if self.static else self.transition(torch.cat([item, outcome[:, None]], dim=-1), h)

    def forward(self, root: torch.Tensor, items: torch.Tensor, outcomes: torch.Tensor) -> torch.Tensor:
        h = self.encoder(root); logits = []
        for t in range(items.shape[1]):
            logits.append(self.predict(h, items[:, t]))
            h = self.step(h, items[:, t], outcomes[:, t])
        return torch.stack(logits, dim=1)


def binary_metrics(prob: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(prob), 1e-7, 1 - 1e-7); y = np.asarray(y)
    ece = 0.
    for j in range(10):
        mask = (prob >= j / 10) & (prob < (j + 1) / 10 if j < 9 else prob <= 1)
        if mask.any():
            ece += float(mask.mean() * abs(prob[mask].mean() - y[mask].mean()))
    return {"logloss": float(-(y * np.log(p) + (1-y)*np.log(1-p)).mean()),
            "brier": float(np.mean((prob-y)**2)), "ece": ece, "positive_rate": float(y.mean()), "n": int(y.size)}
