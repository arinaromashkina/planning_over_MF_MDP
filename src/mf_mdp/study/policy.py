"""List policy and GRPO objective; sampled outcomes are not policy actions."""
from __future__ import annotations
import torch
from torch import nn


class ListPolicy(nn.Module):
    def __init__(self, feature_dim: int, item_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim + item_dim + 2, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, root_features: torch.Tensor, prefix_mean: torch.Tensor,
                position: int, k: int = 10) -> torch.Tensor:
        shape = root_features.shape[:-1]
        prefix = prefix_mean[:, None, :].expand(-1, root_features.shape[1], -1)
        position_features = torch.ones((*shape, 2), device=root_features.device)
        position_features[..., 0] *= position / k
        position_features[..., 1] *= float(position == 0)
        return self.net(torch.cat([root_features, prefix, position_features], dim=-1)).squeeze(-1)


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not torch.all(mask.any(-1)):
        raise ValueError("An empty support must terminate before computing probabilities")
    return torch.log_softmax(logits.masked_fill(~mask, -torch.inf), dim=-1)


def exact_kl(logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Replace -inf before subtracting; masking nan after subtraction can poison gradients.
    logp_safe = logp.masked_fill(~mask, 0.)
    reference_safe = ref_logp.masked_fill(~mask, 0.)
    return (logp.exp() * (logp_safe - reference_safe)).sum(-1)


def group_advantages(rewards: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    return ((rewards - rewards.mean(-1, keepdim=True)) /
            (rewards.std(-1, correction=0, keepdim=True) + epsilon)).detach()


def clipped_surrogate(logp: torch.Tensor, old_logp: torch.Tensor,
                      advantage: torch.Tensor, epsilon: float = .2) -> torch.Tensor:
    ratio = (logp - old_logp.detach()).exp()
    return torch.minimum(ratio * advantage.detach(), ratio.clamp(1-epsilon, 1+epsilon) * advantage.detach())


@torch.no_grad()
def rollout(policy: ListPolicy, features: torch.Tensor, item_vectors: torch.Tensor,
            mask: torch.Tensor, k: int = 10, sample: bool = True) -> dict[str, torch.Tensor]:
    """Store the same support and prefix needed for exact log-probability replay."""
    prefix_sum = torch.zeros((len(features), item_vectors.shape[-1]), device=features.device)
    available = mask.clone(); choices=[]; masks=[]; old_logp=[]; means=[]; active=[]
    for t in range(k):
        valid = available.any(-1)
        support = available.clone(); support[~valid,0] = True
        mean = prefix_sum / max(t,1)
        lp = masked_log_probs(policy(features,mean,t,k),support)
        action = torch.multinomial(lp.exp(),1).squeeze(1) if sample else lp.argmax(-1)
        choices.append(action); masks.append(support); means.append(mean.clone()); active.append(valid)
        old_logp.append(lp.gather(1,action[:,None]).squeeze(1))
        chosen = item_vectors[torch.arange(len(features),device=features.device), action]
        prefix_sum += chosen * valid[:,None]
        available.scatter_(1,action[:,None],False)
    return {"actions":torch.stack(choices,1),"masks":torch.stack(masks,1),
            "old_logp":torch.stack(old_logp,1),"prefix_means":torch.stack(means,1),"active":torch.stack(active,1)}
