"""COPY of build_cache_roman.py made generic in the candidate periods: any list of periods works. --cands = per-task parquet path containing {task} (default: our MCA output); --period-col = the list column of periods,
best first; --score-col = the list column of scores, or "none" = scores from the rank (rank 1 -> 0, rank 2 -> -1, ...), so the
ranking target prefers the top of the list. Examples: our MCA (the default, mca_P / mca_S); our Lomb-Scargle top 50:
  --cands /fred/oz480/aagrawal/roman/full_step1_20261210/task_{task:04d}.parquet --period-col LS --score-col none
Any other source works if written per task with a key column (dataset:skycell:diaObjectId) and a list of periods.
Earlier docstring:
Roman pretraining cache, one shard per task of roman_full_tasks_20261210.csv (array job), then --finalize.

Per task: reads Prof. Coughlin's SCOPE light-curve table for that skycell and id range (READ ONLY), prepared like our Roman
period search (psfFlux > 0, psfFluxErr > 0, scope's _flux_to_mag, F062..F213), and the task's MCA top-50 candidates and
scores (full_mca_20261210/mca_task_NNNN.parquet). Each object becomes one cache entry through src_roman_pre's build_object
with the settings of the best DP2 model's cache (cache_fullA: spike filter 1 mag, no magnitude transform, no scaling, exact
duplicate periods removed, >= 20 points) EXCEPT the 5-minute cadence filter, which is OFF (Roman samples every 2-11 min;
it would drop 82% of Q's points). Errors are kept (used only with --use-errors).

Integer id (the model needs int64): rid = task * 100000 + diaObjectId (diaObjectId < 53,013 everywhere; task = one skycell
and id range), so the same object always gets the same rid. ids_NNNN.parquet maps rid -> key, dataset, ra, dec.

Writes OUT/shard_NNNN.npz, OUT/counts_NNNN.json, OUT/ids_NNNN.parquet, OUT/mca_NNNN.npz. A task whose shard exists is skipped.
--finalize writes OUT/meta.json, OUT/ids.parquet and the MCA score table OUT/mca_scores.npz (oid = rid; per object, the
candidates sorted by period, higher score first among equal periods, as make_mca_scores_full.py did for DP2).
Usage: python build_cache_roman_b.py OUT TASK_ID [--cands FMT --period-col C --score-col C|none]
       python build_cache_roman_b.py OUT finalize [the same options; recorded in meta.json]"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src_roman_pre"))
sys.path.insert(0, "/fred/oz480/aagrawal/umn/scope-ml")
from build_cache import _write_shard, dataset_sha256  # noqa: E402
from dataset import BANDS, build_object  # noqa: E402
from scope.surveys.rubin import _flux_to_mag  # noqa: E402

TASKS = "/fred/oz480/aagrawal/roman/roman_full_tasks_20261210.csv"
MCA = "/fred/oz480/aagrawal/roman/full_mca_20261210/mca_task_{task:04d}.parquet"
R = "/fred/oz480/mcoughli/roman/roman_release_files"
FILES = {"M": R + "/scope/roman_m_{c}_f146.parquet", "Q": R + "/q/scope/roman_q_{c}.parquet",
         "Kepler": R + "/kepler/scope/roman_kepler_{c}.parquet", "M13": R + "/m13/scope/roman_m13_{c}_f146.parquet"}
OPTIONS = dict(min_points=20, spike_floor=1.0, min_cadence_minutes=None, mag_transform=None, scale_kind="none",
               period_merge="exact")
RID_STRIDE = 100_000


def build_task(out, tid, cands_fmt=MCA, period_col="mca_P", score_col="mca_S"):
    shard = out / f"shard_{tid:04d}.npz"
    if shard.exists():
        print(f"{shard} exists - skipped")
        return
    task = pd.read_csv(TASKS).set_index("task").loc[tid]
    cols = ["key", period_col] + ([] if score_col == "none" else [score_col])
    m = pq.read_table(cands_fmt.format(task=tid), columns=cols).to_pandas()
    scores = m[score_col] if score_col != "none" else [None] * len(m)
    cands = {}
    for k, p, s in zip(m.key, m[period_col], scores):
        if p is None or np.isscalar(p) or not len(p):
            continue
        p = np.asarray(p, np.float64)
        cands[k] = (p, -np.arange(len(p), dtype=np.float64) if s is None else np.asarray(s, np.float64))
    d = pq.read_table(FILES[task.dataset].format(c=task.skycell),
                      columns=["diaObjectId", "band", "expMidptMJD", "psfFlux", "psfFluxErr", "ra", "dec"],
                      filters=[("diaObjectId", ">=", int(task.id_lo)), ("diaObjectId", "<", int(task.id_hi))]).to_pandas()
    d = d[(d.psfFlux > 0) & (d.psfFluxErr > 0) & d.band.isin(BANDS)]
    objects, ids, mca_rows = [], [], []
    skipped = {"no_candidates": 0, "too_few_points": 0}
    for oid, x in d.groupby("diaObjectId", sort=True):
        key = f"{task.dataset}:{task.skycell}:{oid}"
        if key not in cands:
            skipped["no_candidates"] += 1
            continue
        mag, err = _flux_to_mag(x.psfFlux.to_numpy(float), x.psfFluxErr.to_numpy(float))
        rid = tid * RID_STRIDE + int(oid)
        rows = pd.DataFrame({"diaObjectId": rid, "mjd": x.expMidptMJD.to_numpy(float), "band": x.band.to_numpy(),
                             "mag": mag, "err": err})
        P, S = cands[key]
        obj = build_object(rows, P, **OPTIONS)
        if obj is None:
            skipped["too_few_points"] += 1
            continue
        objects.append(obj)
        ids.append((rid, key, task.dataset, float(np.median(x.ra)), float(np.median(x.dec)), len(obj["t"])))
        ok = np.isfinite(P) & (P > 0) & np.isfinite(S)
        p32, s32 = P[ok].astype(np.float32), S[ok].astype(np.float32)
        o = np.lexsort((-s32, p32))
        mca_rows.append((rid, p32[o], s32[o]))
    if objects:
        _write_shard(out / f"partial_shard_{tid:04d}.npz", objects)
    counts = {"objects": len(objects), "points": int(sum(len(o["t"]) for o in objects)),
              "periods": int(sum(len(o["periods"]) for o in objects)), "skipped_by_reason": skipped}
    pd.DataFrame(ids, columns=["rid", "key", "dataset", "ra", "dec", "n_points"]).to_parquet(out / f"ids_{tid:04d}.parquet",
                                                                                             index=False)
    np.savez(out / f"mca_{tid:04d}.npz", oid=np.array([r[0] for r in mca_rows], np.int64),
             counts=np.array([len(r[1]) for r in mca_rows], np.int64),
             period=np.concatenate([r[1] for r in mca_rows]) if mca_rows else np.empty(0, np.float32),
             score=np.concatenate([r[2] for r in mca_rows]) if mca_rows else np.empty(0, np.float32))
    (out / f"counts_{tid:04d}.json").write_text(json.dumps(counts))
    if objects:  # the shard appears last, so an existing shard means a complete task
        (out / f"partial_shard_{tid:04d}.npz").rename(shard)
    print(f"task {tid}: {task.dataset} {task.skycell} -> {counts}", flush=True)


def finalize(out, cands_fmt=MCA, period_col="mca_P", score_col="mca_S"):
    n_tasks = len(pd.read_csv(TASKS))
    missing = [t for t in range(n_tasks) if not (out / f"counts_{t:04d}.json").exists()]
    assert not missing, f"{len(missing)} tasks not built yet, e.g. {missing[:10]}"
    tot = {"objects": 0, "points": 0, "periods": 0}
    skipped = {"no_candidates": 0, "too_few_points": 0}
    for t in range(n_tasks):
        c = json.loads((out / f"counts_{t:04d}.json").read_text())
        for k in tot:
            tot[k] += c[k]
        for k in skipped:
            skipped[k] += c["skipped_by_reason"][k]
    shards = sorted(out.glob("shard_*.npz"))
    ids = pd.concat([pd.read_parquet(out / f"ids_{t:04d}.parquet") for t in range(n_tasks)], ignore_index=True)
    assert ids.rid.is_unique and len(ids) == tot["objects"]
    ids.to_parquet(out / "ids.parquet", index=False)
    oids, counts, per, sco = [], [], [], []
    for t in range(n_tasks):
        with np.load(out / f"mca_{t:04d}.npz") as z:
            oids.append(z["oid"]); counts.append(z["counts"]); per.append(z["period"]); sco.append(z["score"])
    counts = np.concatenate(counts)
    np.savez(out / "mca_scores.npz", oid=np.concatenate(oids), offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
             period=np.concatenate(per), score=np.concatenate(sco))
    meta = {"format_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "dataset_sha256": dataset_sha256(),
            "parameters": {**OPTIONS, "rid": "task * 100000 + diaObjectId"},
            "inputs": {"tasks": TASKS, "candidates": cands_fmt, "period_col": period_col, "score_col": score_col,
                       "light_curves": FILES},
            "counts": {**tot, "skipped_objects": int(sum(skipped.values())), "skipped_by_reason": skipped,
                       "shards": len(shards)}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta["counts"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("task", help="task id, or the word finalize")
    ap.add_argument("--cands", default=MCA, help="per-task parquet path containing {task}")
    ap.add_argument("--period-col", default="mca_P")
    ap.add_argument("--score-col", default="mca_S", help='"none" = scores from the rank')
    a = ap.parse_args()
    assert "{task" in a.cands, "--cands must contain {task}, e.g. .../task_{task:04d}.parquet"
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.task == "finalize":
        finalize(OUT, a.cands, a.period_col, a.score_col)
    else:
        build_task(OUT, int(a.task), a.cands, a.period_col, a.score_col)
