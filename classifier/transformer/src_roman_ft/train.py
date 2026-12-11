"""Fixed-epoch fine-tuning; best.pt is the final-state compatibility filename."""

import argparse
import contextlib
import functools
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

try:
    from .data import (
        FinetuneDataset,
        SideInputs,
        collate_finetune,
        fit_standardisation,
        make_splits,
        partition_for_run,
        read_labels,
    )
    from .losses import HierarchicalLoss
    from .model import FinetuneModel, load_pretrained
    from .source import configure_src, initialise_worker, source_module
    from .taxonomy import Taxonomy
except ImportError:
    from data import (
        FinetuneDataset,
        SideInputs,
        collate_finetune,
        fit_standardisation,
        make_splits,
        partition_for_run,
        read_labels,
    )
    from losses import HierarchicalLoss
    from model import FinetuneModel, load_pretrained
    from source import configure_src, initialise_worker, source_module
    from taxonomy import Taxonomy


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "cache", "pretrained", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--taxonomy", default=str(Path(__file__).with_name("taxonomy_default.json")))
    p.add_argument("--side-table", help="make_side_table_roman.py output (needed for --use-parallax/--use-latitude)")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split-file")
    p.add_argument("--split-mode", choices=("random", "lofo"), default="random")
    p.add_argument("--test-field", type=int)
    p.add_argument("--use-colours", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-parallax", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-latitude", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--holdout-extra", default="")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--blank-p", type=float, default=0.3)
    p.add_argument("--period-weight", type=float, default=1.0)
    p.add_argument("--period-harmonics", choices=("exact", "all"), default="exact")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--no-pretrain", action="store_true")
    p.add_argument("--src", default=str(Path(__file__).resolve().parent.parent / "src_roman_pre"))
    p.add_argument("--device")
    return p


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def autocast_context(device, enabled):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if enabled and device.type == "cuda" else contextlib.nullcontext()
    )


def learning_rate_scale(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps + 1) / max(1, total_steps - warmup_steps))
    return 0.5 * (1 + math.cos(math.pi * progress))


def should_evaluate_oof(epoch, epochs):
    return epoch % 10 == 0 or epoch == epochs


def candidate_summaries(scores, periods, mask):
    scores, periods = scores.float(), periods.float()
    n, k = scores.shape
    top = torch.full((n,), torch.nan, device=scores.device)
    entropy = torch.zeros(n, device=scores.device)
    if k == 0:
        return top, entropy
    valid = mask.bool() & torch.isfinite(scores) & torch.isfinite(periods) & (periods > 0)
    counts = valid.sum(1)
    present = counts > 0
    if present.any():
        selected = scores[present].masked_fill(~valid[present], -torch.inf)
        best = selected.argmax(1)
        top[present] = periods[present].gather(1, best[:, None]).squeeze(1)
        probability = selected.softmax(1)
        raw = -(probability * probability.clamp_min(1e-30).log()).sum(1)
        entropy[present] = torch.where(
            counts[present] > 1,
            raw / counts[present].clamp_min(2).float().log(),
            torch.zeros_like(raw),
        ).clamp(0, 1)
    return top, entropy


@torch.inference_mode()
def oof_macro_f1(model, loader, device, amp):
    model.eval()
    targets, predictions = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        with autocast_context(device, amp):
            output = model(batch)
        valid = batch["target_leaf"] >= 0
        targets.extend(batch["target_leaf"][valid].cpu().tolist())
        predictions.extend(output["logits"][valid].argmax(1).cpu().tolist())
    if not targets:
        return None
    return float(f1_score(
        targets, predictions, labels=np.arange(model.n_leaves),
        average="macro", zero_division=0,
    ))


@torch.inference_mode()
def predict(model, loader, device, amp=False):
    model.eval()
    integers = ("id", "target_leaf", "target_level2", "target_level1", "field", "n_points")
    floats = ("logits", "embedding", "cand_top_period", "cand_entropy", "period_target")
    pieces = {key: [] for key in integers + floats}
    for batch in loader:
        batch = move_batch(batch, device)
        with autocast_context(device, amp):
            output = model(batch)
        _, entropy = candidate_summaries(
            output["cand_scores"], batch["periods"], batch["period_mask"]
        )
        for key in integers:
            pieces[key].append(batch[key].cpu().numpy().astype(np.int64))
        for key, value in (
            ("logits", output["logits"]), ("embedding", output["embedding"]),
            ("cand_top_period", output["top_period"]), ("cand_entropy", entropy),
            ("period_target", batch["period_target"]),
        ):
            pieces[key].append(value.float().cpu().numpy())
    result = {}
    for key, chunks in pieces.items():
        if chunks:
            result[key] = np.concatenate(chunks)
        elif key in ("logits", "embedding"):
            width = model.n_leaves if key == "logits" else model.embedding_dim
            result[key] = np.empty((0, width), dtype=np.float32)
        else:
            result[key] = np.empty(0, dtype=np.int64 if key in integers else np.float32)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if (
        not 0 <= args.fold < 5 or args.seed < 0 or args.epochs < 1
        or args.batch < 1 or args.workers < 0 or not 0 <= args.blank_p <= 1
        or args.period_weight < 0 or args.lr_backbone <= 0
        or args.lr_head <= 0 or args.weight_decay < 0
    ):
        raise ValueError("Invalid training arguments")
    if (args.use_parallax or args.use_latitude) and not args.side_table:
        raise ValueError("--use-parallax / --use-latitude require --side-table")
    source = configure_src(args.src)
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are CPU and CUDA")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    taxonomy = Taxonomy.load(args.taxonomy)
    base, anomaly = read_labels(args.table, taxonomy)
    suffix = f".roman_lofo_{args.test_field}.splits.json" if args.split_mode == "lofo" else ".roman_random.splits.json"
    split_path = (
        Path(args.split_file).resolve() if args.split_file
        else Path(args.table).resolve().with_name(Path(args.table).stem + suffix)
    )
    split = make_splits(base, split_path, args.split_mode, args.test_field)
    extra = tuple(value.strip() for value in args.holdout_extra.split(",") if value.strip())
    frames = partition_for_run(base, anomaly, split, args.fold, taxonomy, extra)
    if not len(frames["train"]):
        raise ValueError("Training set must be nonempty")
    pretrained = torch.load(args.pretrained, map_location="cpu", weights_only=False)
    a = dict(pretrained["args"])
    cache = source_module("cached_dataset").CachedLightCurveDataset(
        args.cache, max_points=int(a["max_points"]), max_periods=int(a["max_periods"]),
        train=False, seed=args.seed,
    )
    side = SideInputs(args.side_table if (args.use_parallax or args.use_latitude) else None)
    stats = fit_standardisation(
        side, frames["train"]["oid"].to_numpy(dtype=np.int64),
        args.use_parallax, args.use_latitude,
    )
    datasets = {
        name: FinetuneDataset(
            cache, frame, taxonomy, side, stats, train=name == "train",
            seed=args.seed, blank_p=args.blank_p,
            use_parallax=args.use_parallax, use_latitude=args.use_latitude,
        )
        for name, frame in frames.items()
    }

    def loader(dataset, shuffle=False, offset=0):
        return DataLoader(
            dataset, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
            collate_fn=collate_finetune,
            worker_init_fn=functools.partial(initialise_worker, src=str(source)),
            generator=torch.Generator().manual_seed(args.seed + offset),
            pin_memory=device.type == "cuda", persistent_workers=False,
        )

    train_loader = loader(datasets["train"], True)
    oof_loader = loader(datasets["oof"], offset=1)
    model = FinetuneModel(
        a, len(taxonomy.LEAVES), args.use_colours, args.use_parallax, args.use_latitude,
        grad_checkpoint=args.grad_checkpoint,
    )
    if not args.no_pretrain:
        load_pretrained(model, pretrained)
    model.to(device)
    targets = datasets["train"].target_leaf
    counts = np.bincount(targets[targets >= 0], minlength=len(taxonomy.LEAVES))
    criterion = HierarchicalLoss(
        taxonomy, counts, period_harmonics=args.period_harmonics
    ).to(device)
    backbone = list(model.fold.parameters()) + list(model.unfolded.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    head = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr_backbone},
         {"params": head, "lr": args.lr_head}],
        weight_decay=args.weight_decay,
    )
    steps = len(train_loader)
    total_steps, warmup_steps = args.epochs * steps, 2 * steps
    base_lrs = [args.lr_backbone, args.lr_head]
    history, step = [], 0
    for epoch in range(1, args.epochs + 1):
        datasets["train"].set_epoch(epoch - 1)
        model.train()
        cls_sum = cls_n = period_sum = period_n = 0
        lr_sums = [0.0, 0.0]
        for batch in train_loader:
            factor = learning_rate_scale(step, total_steps, warmup_steps)
            for index, (group, lr) in enumerate(zip(optimizer.param_groups, base_lrs)):
                group["lr"] = lr * factor
                lr_sums[index] += group["lr"]
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.amp):
                output = model(batch)
            terms = criterion(output, batch)
            loss = terms["classification"] + args.period_weight * terms["period"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = len(batch["id"])
            cls_sum += float(terms["classification"].detach()) * n
            cls_n += n
            period_sum += float(terms["period"].detach()) * terms["period_count"]
            period_n += terms["period_count"]
            step += 1
        diagnostic = (
            oof_macro_f1(model, oof_loader, device, args.amp)
            if should_evaluate_oof(epoch, args.epochs) else None
        )
        row = {
            "epoch": epoch, "train_cls_loss": cls_sum / max(1, cls_n),
            "train_period_loss": period_sum / max(1, period_n),
            "train_period_objects": period_n, "oof_macro_f1": diagnostic,
            "lr": dict(zip(("backbone", "head"), [value / steps for value in lr_sums])),
            "lr_end": dict(zip(("backbone", "head"), [g["lr"] for g in optimizer.param_groups])),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
    config = {
        "n_leaves": len(taxonomy.LEAVES), "use_colours": args.use_colours,
        "use_parallax": args.use_parallax, "use_latitude": args.use_latitude, "dropout": 0.1,
        "grad_checkpoint": args.grad_checkpoint,
        "fold_representation": model.fold_representation,
    }
    saved = {
        "format_version": 1, "model_kind": "neural",
        "training_protocol": "fixed_epochs_final_state", "final_epoch": args.epochs,
        "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "ckpt_args": a, "taxonomy": taxonomy.to_dict(), "standardisation": stats,
        "args": vars(args).copy(), "split_file": str(split_path),
        "split_fingerprint": split["fingerprint"], "fold": args.fold, "seed": args.seed,
        "leaf_counts": counts.tolist(), "model_config": config,
        "leaf_order": list(taxonomy.LEAVES), "level2_order": list(taxonomy.LEVEL2),
        "level1_order": list(taxonomy.LEVEL1),
    }
    # Compatibility filename for Parts 2-3; this is always the final state.
    torch.save(saved, out / "best.pt")
    train_reference = FinetuneDataset(
        cache, frames["train"], taxonomy, side, stats, train=False,
        seed=args.seed, use_parallax=args.use_parallax, use_latitude=args.use_latitude,
    )
    for offset, name in enumerate(("train", "oof", "test", "anomaly"), 10):
        dataset = train_reference if name == "train" else datasets[name]
        predictions = predict(model, loader(dataset, offset=offset), device, args.amp)
        expected = frames[name]["oid"].to_numpy(dtype=np.int64)
        if predictions["id"].dtype != np.int64 or not np.array_equal(predictions["id"], expected):
            raise AssertionError(f"Prediction ids do not match {name}")
        np.savez_compressed(out / f"predictions_{name}.npz", **predictions)
    (out / "standardisation.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    run = {
        "format_version": 1, "training_protocol": "fixed_epochs_final_state",
        "fold": args.fold, "seed": args.seed, "split_file": str(split_path),
        "split_fingerprint": split["fingerprint"],
        "counts": {name: len(frame) for name, frame in frames.items()},
        "label_counts": {
            name: {str(label): int(n) for label, n in frame["label"].value_counts().items()}
            for name, frame in frames.items()
        },
        "final_epoch": args.epochs, "oof_macro_f1": history[-1]["oof_macro_f1"],
        "holdout_extra": list(extra), "leaf_order": list(taxonomy.LEAVES),
        "period_harmonics": args.period_harmonics,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False), encoding="utf-8")
    return run


if __name__ == "__main__":
    main()
