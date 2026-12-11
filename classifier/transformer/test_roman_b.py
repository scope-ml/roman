"""Tests for the Roman classifier code. Tiny, CPU only, synthetic light curves; nothing real is read.
1. units: 8 filters + errors through build_object / collate / normalize_batch; side vector 15; block masking hides >= 30%
   of the points in contiguous time blocks; error channel ON changes the fold scores when errors change, OFF ignores them.
2. end to end: tiny cache -> pretraining (1 epoch, error channel on) -> fine-tuning (1 epoch; colours on, parallax and
   latitude on via a side table) -> classify_roman. Outputs go to a NEW folder test_runs/<time>/ (nothing is deleted).
COPY of test_roman.py with the probability-sum check fixed (it also summed top_period).
Usage (from roman/classifier): python test_roman_b.py"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PRE = HERE / "src_roman_pre"
sys.path.insert(0, str(PRE))
from build_cache import _write_shard  # noqa: E402
from dataset import BANDS, SIDE_DIM, build_object, collate, normalize_batch  # noqa: E402
from fold_branch import FoldBranch  # noqa: E402
from masking import block_mask  # noqa: E402

rng = np.random.default_rng(0)
RUN = HERE / "test_runs" / time.strftime("%Y%m%d_%H%M%S")
RUN.mkdir(parents=True)


def fake_object(rid, period, n_bands, n=None):
    n = n or int(rng.integers(60, 160))
    t = np.sort(rng.uniform(0, 13.0, n))
    bands = rng.choice(BANDS[:n_bands] if n_bands > 1 else ["f146"], n)
    mag = 18 + 0.3 * np.sin(2 * np.pi * t / period) + 0.1 * np.array([BANDS.index(b) for b in bands])
    err = rng.uniform(0.01, 0.05, n)
    mag = mag + rng.normal(0, err)
    rows = pd.DataFrame({"diaObjectId": rid, "mjd": 60000 + t, "band": bands, "mag": mag, "err": err})
    cands = np.r_[period, rng.uniform(0.05, 5, 9)]
    obj = build_object(rows, cands, min_points=20, spike_floor=1.0, min_cadence_minutes=None, mag_transform=None,
                       scale_kind="none", period_merge="exact")
    return obj, cands, rng.uniform(0, 1, len(cands))


# ------------------------------------------------------------------ 1. units
obj, _, _ = fake_object(1, 0.7, 8)
assert obj["side"].shape == (SIDE_DIM,) == (15,), obj["side"].shape
assert len(obj["err"]) == len(obj["t"]) and np.all(obj["err"] > 0)
single, _, _ = fake_object(2, 0.7, 1)
assert np.all(single["side"][7:14] == 1), "single-filter object must flag every colour missing"
b = collate([obj, single])
assert b["err"].shape == b["mag"].shape and b["side"].shape == (2, 15)
nb = normalize_batch(b)
ratio = (nb["err"] / b["err"]).masked_fill(~b["point_mask"], np.nan)
assert torch.allclose((nb["mag"] / b["mag"].clamp_min(1e-9))[0, :3], ratio[0, :3], rtol=1e-4), "err scaled like mag"
hidden = block_mask(b["t"], b["point_mask"], torch.Generator().manual_seed(0))
for r in range(2):
    n_real = int(b["point_mask"][r].sum())
    assert int(hidden[r].sum()) >= round(0.3 * n_real) and n_real - int(hidden[r].sum()) >= 10
print("units: 8 filters, side 15, errors, block masking OK")

torch.manual_seed(0)
for use_errors in (True, False):
    fb = FoldBranch(d_model=32, n_heads=4, n_layers=1, n_cand_layers=1, side_dim=15, use_errors=use_errors).eval()
    b1 = dict(b)
    b2 = dict(b)
    b2["err"] = b["err"] * 3
    with torch.no_grad():
        s1, s2 = fb(b1)["cand_scores"], fb(b2)["cand_scores"]
    changed = not torch.allclose(s1, s2)
    assert changed == use_errors, f"use_errors={use_errors}: scores changed={changed}"
print("error channel: ON uses the errors, OFF ignores them - OK")

# ----------------------------------------------------------- 2. end to end
cache = RUN / "cache"
cache.mkdir()
objects, ids, mca = [], [], []
labels = []
classes = [("RRab", 0.6), ("EW", 0.35), ("DSCT", 0.08)]
for k in range(90):
    rid = 5 * 100000 + k
    lab, period = classes[k % 3]
    o, P, S = fake_object(rid, period, int(rng.integers(1, 9)))
    objects.append(o)
    ids.append((rid, f"Q:fake:{k}", "Q", 80.0 + k * 1e-3, -69.0, len(o["t"])))
    p32, s32 = P.astype(np.float32), S.astype(np.float32)
    order = np.lexsort((-s32, p32))
    mca.append((rid, p32[order], s32[order]))
    labels.append((rid, lab, k % 4, period))
_write_shard(cache / "shard_0000.npz", objects[:50])
_write_shard(cache / "shard_0001.npz", objects[50:])
counts = {"objects": 90, "points": int(sum(len(o["t"]) for o in objects)),
          "periods": int(sum(len(o["periods"]) for o in objects)), "shards": 2}
(cache / "meta.json").write_text(json.dumps({"counts": counts}))
pd.DataFrame(ids, columns=["rid", "key", "dataset", "ra", "dec", "n_points"]).to_parquet(cache / "ids.parquet")
cnt = np.array([len(m[1]) for m in mca])
np.savez(cache / "mca_scores.npz", oid=np.array([m[0] for m in mca], np.int64),
         offsets=np.r_[0, np.cumsum(cnt)].astype(np.int64), period=np.concatenate([m[1] for m in mca]),
         score=np.concatenate([m[2] for m in mca]))
pd.DataFrame(labels, columns=["oid", "label", "field", "period"]).to_csv(RUN / "labels.csv", index=False)
pd.DataFrame({"oid": [i[0] for i in ids], "gal_b": rng.uniform(-40, -30, 90), "parallax": rng.normal(0.1, 0.3, 90),
              "parallax_error": rng.uniform(0.05, 0.5, 90)}).to_parquet(RUN / "side.parquet")


def run(cmd, cwd):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-4000:], r.stderr[-6000:])
        raise SystemExit(f"FAILED ({r.returncode})")
    return r.stdout


run([sys.executable, "train_pretrain.py", "--out", RUN / "pre", "--cache", cache, "--encoder", "rope", "--d-model", 32,
     "--n-heads", 4, "--fold-layers", 1, "--cand-layers", 1, "--unf-layers", 1, "--n-harm", 2, "--batch", 8,
     "--lr", "3e-4", "--warmup", 2, "--epochs", 1, "--val-frac", "0.2", "--seed", 0, "--fold-chunk", 64, "--workers", 0,
     "--log-every", 5, "--mag-transform", "none", "--likelihood", "laplace", "--fvu-weight", "1.0", "--rank-weight", "1.0",
     "--rank-tau", "0.1", "--fvu-cap", "5.0", "--fvu-kind", "abs", "--side-dim", 15, "--normalize", "--ce-weight", 1,
     "--mca-scores", cache / "mca_scores.npz", "--mca-tau", "1.0", "--use-errors"], PRE)
ck = torch.load(RUN / "pre" / "best.pt", map_location="cpu", weights_only=False)
assert ck["args"]["use_errors"] is True and any(k.endswith("err_proj.weight") for k in ck["model"])
print("pretraining: 1 epoch OK, error channel saved in the checkpoint")

run([sys.executable, "-m", "src_roman_ft.train", "--table", RUN / "labels.csv", "--cache", cache, "--pretrained",
     RUN / "pre" / "best.pt", "--out", RUN / "ft", "--fold", 0, "--seed", 0, "--epochs", 1, "--batch", 8, "--workers", 0,
     "--device", "cpu", "--side-table", RUN / "side.parquet", "--use-parallax", "--use-latitude"], HERE)
ft = torch.load(RUN / "ft" / "best.pt", map_location="cpu", weights_only=False)
assert ft["model_config"]["use_colours"] and ft["model_config"]["use_parallax"] and ft["model_config"]["use_latitude"]
print("fine-tuning: 1 epoch OK (colours, parallax, latitude on)")

run([sys.executable, "-m", "src_roman_ft.train", "--table", RUN / "labels.csv", "--cache", cache, "--pretrained",
     RUN / "pre" / "best.pt", "--out", RUN / "ft_default", "--fold", 0, "--seed", 0, "--epochs", 1, "--batch", 8,
     "--workers", 0, "--device", "cpu", "--split-file", RUN / "labels.roman_random.splits.json"], HERE)
d = torch.load(RUN / "ft_default" / "best.pt", map_location="cpu", weights_only=False)["model_config"]
assert d["use_colours"] and not d["use_parallax"] and not d["use_latitude"], d
print("fine-tuning defaults: colours ON, parallax OFF, latitude OFF - OK")

run([sys.executable, "-m", "src_roman_ft.classify_roman", "--model", RUN / "ft" / "best.pt", "--cache", cache,
     "--out", RUN / "classify", "--side-table", RUN / "side.parquet", "--workers", 0], HERE)
c = pd.read_parquet(RUN / "classify" / "classify_task_0000.parquet")
assert len(c) == 90 and c.key.notna().all() and np.allclose(c[[x for x in c.columns if x.startswith("p_") and x != "p_pred"]].sum(1), 1, atol=1e-4)
print("classify_roman OK:", c.pred.value_counts().to_dict())
print("ALL TESTS PASSED; outputs in", RUN)
