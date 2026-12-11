"""Classify every object of the Roman cache with ONE fine-tuned model (src_roman_ft.train best.pt).
Writes OUT/classify_task_NNNN.parquet: rid, key, n_points, p_<leaf> (softmax over the leaves), predicted leaf, its
probability, and the model's top period. Objects are split into --ntasks contiguous slices (array job).
Run from roman/classifier: python -m src_roman_ft.classify_roman --model RUN/best.pt --cache CACHE --out OUT
    [--side-table SIDE] [--task K --ntasks N]"""
import argparse
import functools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .data import SideInputs, transform_side_inputs
from .model import FinetuneModel
from .source import configure_src, initialise_worker, source_module


class InferenceDataset(Dataset):
    def __init__(self, cache, rows, parallax, latitude, parallax_on, latitude_on):
        self.cache, self.rows = cache, rows
        self.parallax, self.latitude, self.parallax_on, self.latitude_on = parallax, latitude, parallax_on, latitude_on

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        obj = dict(self.cache[int(self.rows[index])])
        obj.update(parallax=self.parallax[index], latitude=self.latitude[index],
                   parallax_on=self.parallax_on[index], latitude_on=self.latitude_on[index])
        return obj


def collate(objects):
    result = source_module("dataset").collate(objects)
    for key in ("parallax_on", "latitude_on"):
        result[key] = torch.tensor([float(o[key]) for o in objects], dtype=torch.float32)
    for key in ("parallax", "latitude"):
        result[key] = torch.from_numpy(np.stack([o[key] for o in objects]).astype(np.float32))
    return result


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--side-table")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--ntasks", type=int, default=1)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--src", default=str(Path(__file__).resolve().parent.parent / "src_roman_pre"))
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"classify_task_{args.task:04d}.parquet"
    if dest.exists():
        print(dest, "exists - skipped")
        return
    source = configure_src(args.src)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg, a, leaves = ck["model_config"], ck["ckpt_args"], list(ck["leaf_order"])
    if (cfg["use_parallax"] or cfg["use_latitude"]) and not args.side_table:
        raise ValueError("this model uses parallax/latitude: give --side-table")
    model = FinetuneModel(a, len(leaves), cfg["use_colours"], cfg["use_parallax"], cfg["use_latitude"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    cache = source_module("cached_dataset").CachedLightCurveDataset(
        args.cache, max_points=int(a["max_points"]), max_periods=int(a["max_periods"]), train=False)
    rows = np.array_split(np.arange(len(cache)), args.ntasks)[args.task]
    ids = np.asarray(cache.ids)[rows].astype(np.int64)
    side = SideInputs(args.side_table if (cfg["use_parallax"] or cfg["use_latitude"]) else None)
    plx, lat, plx_on, lat_on = transform_side_inputs(side, ids, ck["standardisation"], cfg["use_parallax"],
                                                     cfg["use_latitude"])
    loader = DataLoader(InferenceDataset(cache, rows, plx, lat, plx_on, lat_on), batch_size=args.batch,
                        num_workers=args.workers, collate_fn=collate,
                        worker_init_fn=functools.partial(initialise_worker, src=str(source)))
    probs, periods, rids = [], [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
            o = model(batch)
        probs.append(o["logits"].float().softmax(1).cpu().numpy())
        periods.append(o["top_period"].float().cpu().numpy())
        rids.append(batch["id"].cpu().numpy())
    P = np.concatenate(probs) if probs else np.empty((0, len(leaves)))
    res = pd.DataFrame({"rid": np.concatenate(rids) if rids else np.empty(0, np.int64)})
    assert np.array_equal(res.rid.to_numpy(), ids)
    res["n_points"] = (cache.point_offsets[rows + 1] - cache.point_offsets[rows]).astype(np.int64)
    for j, leaf in enumerate(leaves):
        res[f"p_{leaf}"] = P[:, j].astype(np.float32)
    res["pred"] = [leaves[j] for j in P.argmax(1)] if len(P) else []
    res["p_pred"] = P.max(1).astype(np.float32) if len(P) else []
    res["top_period"] = np.concatenate(periods) if periods else []
    keys = pd.read_parquet(Path(args.cache) / "ids.parquet", columns=["rid", "key"])
    res = res.merge(keys, on="rid", how="left")
    tmp = dest.with_suffix(".partial")
    res.to_parquet(tmp, index=False)
    tmp.rename(dest)
    print("wrote", dest, len(res))


if __name__ == "__main__":
    main()
