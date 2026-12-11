"""Classification from one pre-candidate-transformer folded representation."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

try:
    from .source import source_module
except ImportError:
    from source import source_module


FOLD_REPRESENTATION = "top_pre_candidate_rope_v1"


def encode_top_period(fold, batch, cand_scores):
    """Recompute the selected candidate's raw FoldEncoder vector.

    Selection is detached. The encoder pass remains differentiable and mirrors
    the supplied RoPE FoldBranch.forward, including mag_proj and learned pooling.
    No candidate-transformer outputs enter the classification representation.
    """
    if fold.encoder != "rope":
        raise NotImplementedError("Top-period classification requires encoder='rope'")
    t = batch["t"]
    periods = batch["periods"]
    b, k = periods.shape
    vectors = t.new_zeros((b, fold.d_model))
    descriptors = t.new_zeros((b, 2))
    top_period = t.new_full((b,), torch.nan)
    top_index = torch.full((b,), -1, dtype=torch.long, device=t.device)
    present = torch.zeros(b, dtype=torch.bool, device=t.device)
    if k == 0:
        return vectors, descriptors, top_period, top_index, present
    if cand_scores.shape != periods.shape:
        raise ValueError("Candidate score/period shapes differ")
    valid = (
        batch["period_mask"].bool()
        & torch.isfinite(cand_scores)
        & torch.isfinite(periods)
        & (periods > 0)
    )
    present = valid.any(1)
    selected = cand_scores.detach().masked_fill(~valid, -torch.inf).argmax(1)
    objects = present.nonzero(as_tuple=True)[0]
    if not len(objects):
        return vectors, descriptors, top_period, top_index, present
    indices = selected.index_select(0, objects)
    chosen_period = periods[objects, indices]
    chosen_cycles = batch["cycles"][objects, indices]
    top_index = top_index.index_copy(0, objects, indices)
    top_period = top_period.index_copy(0, objects, chosen_period.to(t.dtype))
    descriptor_values = torch.stack(
        (
            chosen_period.clamp_min(1e-12).log10(),
            chosen_cycles.clamp_min(1e-12).log10(),
        ),
        dim=1,
    )
    descriptors = descriptors.index_copy(
        0, objects, descriptor_values.to(descriptors.dtype)
    )

    # mag_proj is required for visible magnitudes in the actual FoldBranch.
    magnitude_tokens = fold.mag_proj(batch["mag"].unsqueeze(-1))
    if getattr(fold, "use_errors", False):  # Roman error channel, as in FoldBranch.forward
        magnitude_tokens = magnitude_tokens + fold.err_proj(batch["err"].float().clamp(0.0, 10.0).unsqueeze(-1))
    point_tokens = magnitude_tokens + fold.band_embed(batch["band"])
    if fold.side_dim > 0 and batch.get("side") is not None:
        point_tokens = point_tokens + fold.side_point(batch["side"])[:, None, :]
    points = fold.point_norm(point_tokens)

    for positions in torch.arange(len(objects), device=t.device).split(fold.fold_chunk):
        rows = objects.index_select(0, positions)
        period = chosen_period.index_select(0, positions)
        phase = torch.remainder(
            t.index_select(0, rows).to(torch.float64)
            / period.to(torch.float64)[:, None],
            1.0,
        ).to(torch.float32)
        args = (
            points.index_select(0, rows),
            phase,
            batch["point_mask"].index_select(0, rows),
        )
        # Default pool_mask is point_mask: pool over every real point.
        if fold.grad_checkpoint and fold.training:
            encoded = checkpoint(fold.fold_encoder, *args, use_reentrant=False)
        else:
            encoded = fold.fold_encoder(*args)
        vectors = vectors.index_copy(0, rows, encoded.to(vectors.dtype))
    return vectors, descriptors, top_period, top_index, present


class FinetuneModel(nn.Module):
    """Roman: side inputs are switches - colours (default ON), Gaia parallax (OFF), galactic latitude (OFF)."""

    def __init__(
        self, ckpt_args, n_leaves, use_colours=True, use_parallax=False, use_latitude=False,
        dropout=0.1, grad_checkpoint=False,
    ):
        super().__init__()
        a = dict(ckpt_args)
        side_dim = source_module("dataset").SIDE_DIM
        if int(a["side_dim"]) != side_dim or n_leaves < 1:
            raise ValueError(f"Require side_dim={side_dim} and at least one leaf")
        use_errors = bool(a.get("use_errors", False))
        FoldBranch = source_module("fold_branch").FoldBranch
        UnfoldedBranch = source_module("unfolded_branch").UnfoldedBranch
        self.fold = FoldBranch(
            d_model=a["d_model"], n_heads=a["n_heads"],
            n_layers=a["fold_layers"], n_cand_layers=a["cand_layers"],
            n_harm=a["n_harm"], fold_chunk=a["fold_chunk"],
            encoder=a["encoder"], point_head=False, side_dim=a["side_dim"],
            grad_checkpoint=grad_checkpoint, dropout=dropout, use_errors=use_errors,
        )
        if self.fold.encoder != "rope":
            raise NotImplementedError("Top-period classification requires RoPE")
        self.unfolded = UnfoldedBranch(
            d_model=a["d_model"], n_heads=a["n_heads"],
            n_layers=a["unf_layers"], side_dim=a["side_dim"],
            grad_checkpoint=grad_checkpoint, dropout=dropout, use_errors=use_errors,
        )
        self.fold_representation = FOLD_REPRESENTATION
        self.n_colours = (side_dim - 1) // 2
        self.use_colours = bool(use_colours)
        self.use_parallax = bool(use_parallax)
        self.use_latitude = bool(use_latitude)
        self.embedding_dim = (
            2 * int(a["d_model"]) + 2
            + (3 if self.use_parallax else 0) + (2 if self.use_latitude else 0)
        )
        self.n_leaves = int(n_leaves)
        self.head = nn.Sequential(
            nn.Linear(self.embedding_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, self.n_leaves),
        )

    def forward(self, batch):
        if not self.use_colours:  # no colour information: colours 0, every colour flagged missing
            batch = dict(batch)
            side = batch["side"].clone()
            side[:, :self.n_colours] = 0
            side[:, self.n_colours:2 * self.n_colours] = 1
            batch["side"] = side
        normalised = source_module("dataset").normalize_batch(batch, None)
        normalised.pop("hidden", None)
        folded = self.fold(normalised)
        unfolded = self.unfolded(normalised)
        top, descriptors, period, index, present = encode_top_period(
            self.fold, normalised, folded["cand_scores"]
        )
        pieces = [top, descriptors, unfolded["z"]]
        if self.use_parallax:
            pieces.append(torch.cat(
                (batch["parallax"].float(), batch["parallax_on"].float()[:, None]), 1
            ))
        if self.use_latitude:
            pieces.append(torch.cat(
                (batch["latitude"].float(), batch["latitude_on"].float()[:, None]), 1
            ))
        embedding = torch.cat(pieces, 1)
        return {
            "logits": self.head(embedding),
            "cand_scores": folded["cand_scores"],
            "z_fold": top,
            "z_unf": unfolded["z"],
            "embedding": embedding,
            "top_period": period,
            "top_index": index,
            "top_valid": present,
        }


def load_pretrained(model, ckpt):
    if isinstance(ckpt, (str, Path)):
        ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "model" not in ckpt:
        raise ValueError("Checkpoint has no model state_dict")
    state = ckpt["model"]
    for name, branch in (("fold", model.fold), ("unfolded", model.unfolded)):
        prefix = name + "."
        branch_state = {
            key[len(prefix):]: value for key, value in state.items()
            if key.startswith(prefix)
        }
        incompatible = branch.load_state_dict(branch_state, strict=False)
        unexpected = [
            key for key in incompatible.unexpected_keys
            if not (
                key == "mask_embedding"
                or (name == "fold" and key.startswith("point_head."))
            )
        ]
        if incompatible.missing_keys or unexpected:
            raise AssertionError(
                f"{name}: missing={incompatible.missing_keys}, unexpected={unexpected}"
            )
    return model
