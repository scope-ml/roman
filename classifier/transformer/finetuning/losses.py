"""Hierarchical classification and exact/alias candidate-period objectives."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def effective_number_weights(counts, beta=0.999):
    if not 0 <= beta < 1:
        raise ValueError("beta must be in [0, 1)")
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 0):
        raise ValueError("counts must be a nonnegative vector")
    present = counts > 0
    weights = np.zeros(len(counts), dtype=np.float64)
    if present.any():
        weights[present] = (
            1.0 if beta == 0 else
            (1 - beta) / (-np.expm1(counts[present] * math.log(beta)))
        )
        weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def hierarchical_probabilities(logits, taxonomy):
    leaf = logits.float().softmax(-1)
    level2 = leaf.new_zeros((len(leaf), len(taxonomy.LEVEL2)))
    level1 = leaf.new_zeros((len(leaf), len(taxonomy.LEVEL1)))
    level2.index_add_(1, taxonomy.leaf_to_level2.to(leaf.device), leaf)
    level1.index_add_(1, taxonomy.leaf_to_level1.to(leaf.device), leaf)
    return {"leaf": leaf, "level2": level2, "level1": level1}


def _group_log_probabilities(log_leaf, mapping, count):
    mapping = mapping.to(log_leaf.device)
    return torch.stack([
        torch.logsumexp(log_leaf[:, mapping == index], 1)
        for index in range(count)
    ], 1)


def period_loss(
    cand_scores, periods, period_mask, period_target, periodic,
    tolerance=0.02, harmonics="exact",
):
    """Return (mean loss, contributing count); exact P is the default."""
    if harmonics not in {"exact", "all"}:
        raise ValueError("harmonics must be exact or all")
    scores = cand_scores.float()
    # Multiplying -inf by zero would create NaNs in the no-contributor case.
    zero = scores.masked_fill(~torch.isfinite(scores), 0).sum() * 0
    if scores.shape[1] == 0:
        return zero, 0
    periods = periods.float()
    target = period_target.float()
    valid = (
        period_mask.bool() & torch.isfinite(scores)
        & torch.isfinite(periods) & (periods > 0)
    )
    eligible = periodic.bool() & torch.isfinite(target) & (target > 0)
    safe_target = torch.where(eligible, target, torch.ones_like(target))
    factors = [1.0] if harmonics == "exact" else [1.0, 0.5, 2.0]
    aliases = safe_target[:, None] * scores.new_tensor(factors)
    # Allow only a small float32 rounding tolerance at the boundary.
    positive = (
        (periods[:, :, None] / aliases[:, None, :] - 1).abs()
        <= tolerance + 4 * torch.finfo(torch.float32).eps
    ).any(-1)
    positive &= valid & eligible[:, None]
    contributing = positive.any(1)
    count = int(contributing.sum().item())
    if not count:
        return zero, 0
    selected = scores[contributing]
    denominator = torch.logsumexp(
        selected.masked_fill(~valid[contributing], -torch.inf), 1
    )
    numerator = torch.logsumexp(
        selected.masked_fill(~positive[contributing], -torch.inf), 1
    )
    return (denominator - numerator).mean(), count


class HierarchicalLoss(nn.Module):
    def __init__(
        self, taxonomy, training_counts, beta=0.999,
        lambda1=0.5, lambda2=0.5, period_harmonics="exact",
    ):
        super().__init__()
        if len(training_counts) != len(taxonomy.LEAVES):
            raise ValueError("training_counts must have one entry per leaf")
        if period_harmonics not in {"exact", "all"}:
            raise ValueError("period_harmonics must be exact or all")
        self.register_buffer("weights", effective_number_weights(training_counts, beta))
        self.register_buffer("leaf_to_level2", taxonomy.leaf_to_level2.clone())
        self.register_buffer("leaf_to_level1", taxonomy.leaf_to_level1.clone())
        self.n_level2 = len(taxonomy.LEVEL2)
        self.n_level1 = len(taxonomy.LEVEL1)
        self.periodic_index = taxonomy.periodic_index
        self.lambda1, self.lambda2 = float(lambda1), float(lambda2)
        self.period_harmonics = period_harmonics

    def forward(self, output, batch):
        logits = output["logits"].float()
        log_leaf = F.log_softmax(logits, -1)
        targets = batch["target_leaf"]
        valid = targets >= 0
        if valid.any():
            if self.weights[targets[valid]].sum() <= 0:
                raise ValueError("Leaf targets have zero total training weight")
            leaf = F.nll_loss(log_leaf[valid], targets[valid], weight=self.weights)
        else:
            leaf = logits.sum() * 0
        grouped = []
        for key, mapping, count in (
            ("target_level2", self.leaf_to_level2, self.n_level2),
            ("target_level1", self.leaf_to_level1, self.n_level1),
        ):
            target = batch[key]
            selected = target >= 0
            grouped.append(
                F.nll_loss(
                    _group_log_probabilities(log_leaf, mapping, count)[selected],
                    target[selected],
                ) if selected.any() else logits.sum() * 0
            )
        level2, level1 = grouped
        period, count = period_loss(
            output["cand_scores"], batch["periods"], batch["period_mask"],
            batch["period_target"],
            batch["target_level1"] == self.periodic_index,
            harmonics=self.period_harmonics,
        )
        return {
            "classification": leaf + self.lambda2 * level2 + self.lambda1 * level1,
            "period": period,
            "leaf": leaf, "level2": level2, "level1": level1,
            "period_count": count,
        }
