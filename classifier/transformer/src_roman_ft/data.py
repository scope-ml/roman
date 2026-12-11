"""Integer-safe labels, frozen folds, side inputs, and augmentation."""

import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, get_worker_info

try:
    from .source import source_module
except ImportError:
    from source import source_module


def read_labels(path, taxonomy):
    frame = pd.read_csv(
        path, dtype={"oid": "int64", "label": "string", "field": "int64"}
    )
    required = {"oid", "label", "field"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Labels table requires {sorted(required)}")
    if frame["oid"].duplicated().any():
        raise ValueError("Duplicate oids in labels table")
    if frame[["oid", "label", "field"]].isna().any().any():
        raise ValueError("oid, label, and field cannot be missing")
    if "period" not in frame:
        frame["period"] = np.nan
    frame["period"] = pd.to_numeric(frame["period"], errors="coerce")
    known = set(taxonomy.LEAVES) | set(taxonomy.parent_targets)
    allowed = known | set(taxonomy.holdout)
    valid = frame["label"].isin(allowed)
    print(f"Dropped {int((~valid).sum())} rows with unknown labels", flush=True)
    frame = frame.loc[valid].copy().reset_index(drop=True)
    base = frame.loc[frame["label"].isin(known)].copy().reset_index(drop=True)
    anomaly = frame.loc[frame["label"].isin(taxonomy.holdout)].copy()
    return base, anomaly.reset_index(drop=True)


def _fingerprint(frame):
    digest = hashlib.sha256()
    ids = frame["oid"].to_numpy(dtype=np.int64)
    labels = frame["label"].to_numpy(dtype=str)
    fields = frame["field"].to_numpy(dtype=np.int64)
    for index in np.argsort(ids):
        digest.update(
            f"{int(ids[index])}\t{labels[index]}\t{int(fields[index])}\n".encode()
        )
    return digest.hexdigest()


def _stratified_take(frame, fraction, seed, minimum_remaining):
    rng = np.random.default_rng(seed)
    ids = frame["oid"].to_numpy(dtype=np.int64)
    labels = frame["label"].to_numpy(dtype=str)
    selected = []
    for label in sorted(set(labels)):
        group = rng.permutation(np.flatnonzero(labels == label))
        capacity = max(0, len(group) - minimum_remaining)
        count = min(capacity, max(1, int(np.floor(len(group) * fraction + 0.5))))
        selected.extend(int(value) for value in ids[group[:count]])
    return sorted(selected)


def _subset(frame, ids):
    return frame.loc[frame["oid"].isin(ids)].copy().reset_index(drop=True)


def _manifest_ids(values):
    if not isinstance(values, list) or any(
        type(value) is not int
        or not np.iinfo(np.int64).min <= value <= np.iinfo(np.int64).max
        for value in values
    ):
        raise ValueError("Split ids must be JSON int64 integers, never floats")
    return values.copy()


def _canonical_split(split):
    """Ignore legacy carve-outs; frozen TEST and FOLDS remain authoritative."""
    if split.get("version") not in (1, 2):
        raise ValueError("Unsupported split version")
    if "early_stop" in split:
        print(
            "Ignoring legacy early_stop carve-out; training uses all four "
            "remaining folds. The split file is not rewritten.",
            flush=True,
        )
    result = dict(split)
    result.pop("early_stop", None)
    result.pop("early_stop_seed_base", None)
    result["version"] = 2
    result["test"] = _manifest_ids(split["test"])
    if len(split["folds"]) != 5:
        raise ValueError("Split manifest must contain five folds")
    result["folds"] = [_manifest_ids(values) for values in split["folds"]]
    result["train"] = [
        sorted(
            oid
            for other in range(5) if other != fold
            for oid in result["folds"][other]
        )
        for fold in range(5)
    ]
    return result


def _validate_split(split, ids):
    ids = np.asarray(ids)
    if ids.dtype != np.dtype("int64") or ids.ndim != 1:
        raise ValueError("Split population ids must be int64")
    universe = set(map(int, ids))
    if len(universe) != len(ids):
        raise ValueError("Duplicate split population ids")
    test = split["test"]
    folds = split["folds"]
    if len(folds) != 5 or len(split["train"]) != 5:
        raise ValueError("Split manifest must contain five folds")
    flattened = test + [oid for fold in folds for oid in fold]
    if len(flattened) != len(set(flattened)) or set(flattened) != universe:
        raise ValueError("Test/fold partition is not a disjoint cover")
    for k in range(5):
        parts = [split["train"][k], folds[k], test]
        combined = [oid for part in parts for oid in part]
        if len(combined) != len(set(combined)) or set(combined) != universe:
            raise ValueError(f"Fold {k} train/OOF/test overlap or omission")


def make_splits(frame, path, mode="random", test_field=None):
    """Create or reload fixed TEST/FOLDS, with all four other folds for training."""
    if mode not in {"random", "lofo"}:
        raise ValueError("split mode must be random or lofo")
    if mode == "lofo" and test_field is None:
        raise ValueError("lofo requires test_field")
    path = Path(path)
    identity = {
        "fingerprint": _fingerprint(frame),
        "mode": mode,
        "test_field": int(test_field) if mode == "lofo" else None,
        "test_seed": 12345,
        "fold_seed": 777,
    }
    ids = frame["oid"].to_numpy(dtype=np.int64)
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key, value in identity.items():
            if raw.get(key) != value:
                raise ValueError(f"Split file does not match current inputs: {key}")
        split = _canonical_split(raw)
        _validate_split(split, ids)
        return split

    if mode == "lofo":
        test = sorted(
            map(
                int,
                frame.loc[
                    frame["field"] == test_field, "oid"
                ].to_numpy(dtype=np.int64),
            )
        )
    else:
        test = _stratified_take(frame, 0.2, 12345, minimum_remaining=2)

    remaining = frame.loc[~frame["oid"].isin(test)].reset_index(drop=True)
    rem_ids = remaining["oid"].to_numpy(dtype=np.int64)
    labels = remaining["label"].to_numpy(dtype=str)
    folds = [[] for _ in range(5)]
    rng = np.random.default_rng(777)
    for label in sorted(set(labels)):
        group = rng.permutation(np.flatnonzero(labels == label))
        sizes = np.asarray([len(fold) for fold in folds])
        start = int(rng.choice(np.flatnonzero(sizes == sizes.min())))
        for position, index in enumerate(group):
            folds[(start + position) % 5].append(int(rem_ids[index]))
    folds = [sorted(fold) for fold in folds]
    split = _canonical_split(dict(identity, version=2, test=test, folds=folds))
    _validate_split(split, ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def partition_for_run(base, anomaly, split, fold, taxonomy, holdout_extra=()):
    if not 0 <= fold < 5:
        raise ValueError("fold must be in 0..4")
    extra = set(holdout_extra)
    invalid = extra - set(taxonomy.LEAVES)
    if invalid:
        raise ValueError(f"Extra holdouts must be leaf names: {sorted(invalid)}")
    extra_rows = base.loc[base["label"].isin(extra)]
    eligible = base.loc[~base["label"].isin(extra)]
    # Derive from FOLDS, including when callers pass a raw legacy manifest.
    training_ids = [
        oid for other in range(5) if other != fold
        for oid in split["folds"][other]
    ]
    frames = {
        "train": _subset(eligible, training_ids),
        "oof": _subset(eligible, split["folds"][fold]),
        "test": _subset(eligible, split["test"]),
        "anomaly": pd.concat([anomaly, extra_rows], ignore_index=True),
    }
    seen = set()
    for name, frame in frames.items():
        ids = set(map(int, frame["oid"].to_numpy(dtype=np.int64)))
        if seen & ids or len(ids) != len(frame):
            raise ValueError(f"Overlapping or duplicated ids in {name}")
        seen |= ids
        print(
            f"{name}: {len(frame)} objects; "
            f"{frame['label'].value_counts().sort_index().to_dict()}",
            flush=True,
        )
    expected = set(base["oid"].to_numpy(dtype=np.int64)) | set(
        anomaly["oid"].to_numpy(dtype=np.int64)
    )
    if seen != expected:
        raise ValueError("Run partitions do not cover all recognised objects")
    return frames


class SideInputs:
    """Roman side table (make_side_table_roman.py): oid (= rid), parallax, parallax_error (Gaia, mas; NaN when absent),
    gal_b (deg). All alignment uses integer indices."""

    def __init__(self, path=None):
        self.ids = np.empty(0, dtype=np.int64)
        self.parallax = np.empty(0, dtype=np.float64)
        self.parallax_error = np.empty(0, dtype=np.float64)
        self.gal_b = np.empty(0, dtype=np.float64)
        if path:
            frame = pd.read_parquet(path, columns=["oid", "parallax", "parallax_error", "gal_b"])
            if frame["oid"].dtype != np.dtype("int64"):
                raise ValueError("Side-table oid must be int64")
            if frame["oid"].duplicated().any():
                raise ValueError("Duplicate side-table oids")
            self.ids = frame["oid"].to_numpy(dtype=np.int64, copy=True)
            self.parallax = frame["parallax"].to_numpy(dtype=np.float64)
            self.parallax_error = frame["parallax_error"].to_numpy(dtype=np.float64)
            self.gal_b = frame["gal_b"].to_numpy(dtype=np.float64)
        self.index = pd.Index(self.ids)

    def raw(self, ids):
        ids = np.asarray(ids)
        if ids.dtype != np.dtype("int64"):
            raise ValueError("Side-input ids must be int64")
        rows = self.index.get_indexer(ids)
        found = rows >= 0
        out = {key: np.full(len(ids), np.nan) for key in ("parallax", "parallax_error", "abs_b")}
        out["parallax"][found] = self.parallax[rows[found]]
        out["parallax_error"][found] = self.parallax_error[rows[found]]
        out["abs_b"][found] = np.abs(self.gal_b[rows[found]])
        return out


def _median_iqr(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return 0.0, 1.0
    q25, median, q75 = np.percentile(finite, [25, 50, 75])
    return float(median), float(max(q75 - q25, 1e-3))


def fit_standardisation(side_inputs, training_ids, use_parallax=False, use_latitude=False):
    raw = side_inputs.raw(np.asarray(training_ids, dtype=np.int64))
    plx_median, plx_iqr = _median_iqr(raw["parallax"]) if use_parallax else (0.0, 1.0)
    b_median, b_iqr = _median_iqr(raw["abs_b"]) if use_latitude else (0.0, 1.0)
    return {
        "version": 2,
        "parallax_median": plx_median, "parallax_iqr": plx_iqr,
        "abs_b_median": b_median, "abs_b_iqr": b_iqr,
        "clip": 10.0, "iqr_floor": 1e-3,
        "fit_ids_sha256": hashlib.sha256(
            np.sort(np.asarray(training_ids, dtype=np.int64)).astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "fit_count": int(len(training_ids)),
    }


def transform_side_inputs(side_inputs, ids, stats, use_parallax=False, use_latitude=False):
    """parallax block = [standardised parallax, parallax / error clipped to +-10 then / 10]; latitude block = standardised
    |b|. Each has an 'on' flag (0 when switched off or missing)."""
    raw = side_inputs.raw(np.asarray(ids, dtype=np.int64))
    n = len(ids)
    parallax = np.zeros((n, 2), dtype=np.float32)
    parallax_on = np.zeros(n, dtype=np.float32)
    latitude = np.zeros((n, 1), dtype=np.float32)
    latitude_on = np.zeros(n, dtype=np.float32)
    if use_parallax:
        ok = np.isfinite(raw["parallax"]) & np.isfinite(raw["parallax_error"]) & (raw["parallax_error"] > 0)
        parallax[ok, 0] = np.clip((raw["parallax"][ok] - stats["parallax_median"]) / max(stats["parallax_iqr"], 1e-3),
                                  -10, 10)
        parallax[ok, 1] = np.clip(raw["parallax"][ok] / raw["parallax_error"][ok], -10, 10) / 10
        parallax_on[ok] = 1
    if use_latitude:
        ok = np.isfinite(raw["abs_b"])
        latitude[ok, 0] = np.clip((raw["abs_b"][ok] - stats["abs_b_median"]) / max(stats["abs_b_iqr"], 1e-3), -10, 10)
        latitude_on[ok] = 1
    return parallax, latitude, parallax_on, latitude_on


class FinetuneDataset(Dataset):
    def __init__(
        self,
        cache,
        frame,
        taxonomy,
        side_inputs,
        standardisation,
        train=False,
        seed=0,
        blank_p=0.3,
        use_parallax=False,
        use_latitude=False,
    ):
        if not 0 <= blank_p <= 1:
            raise ValueError("blank_p must be between 0 and 1")
        self.cache = copy.copy(cache)
        self.cache.train = bool(train)
        self.cache.seed = int(seed)
        self.train = bool(train)
        self.seed = int(seed)
        self.epoch = 0
        self.blank_p = float(blank_p)
        self.ids = frame["oid"].to_numpy(dtype=np.int64, copy=True)
        self.fields = frame["field"].to_numpy(dtype=np.int64, copy=True)
        self.labels = frame["label"].to_numpy(dtype=str)
        if np.asarray(cache.ids).dtype != np.dtype("int64"):
            raise ValueError("Cache ids must be int64")
        if len(np.unique(cache.ids)) != len(cache.ids):
            raise ValueError("Duplicate cache ids")
        self.cache_rows = pd.Index(cache.ids).get_indexer(self.ids)
        if np.any(self.cache_rows < 0):
            absent = self.ids[self.cache_rows < 0]
            raise ValueError(f"{len(absent)} labelled ids are absent from cache")

        targets = np.asarray(
            [taxonomy.target(label) for label in self.labels], dtype=np.int64
        ).reshape(-1, 3)
        self.target_leaf = targets[:, 0]
        self.target_level2 = targets[:, 1]
        self.target_level1 = targets[:, 2]
        periods = frame["period"].to_numpy(dtype=np.float64, copy=True)
        valid_period = (
            (self.target_level1 == taxonomy.periodic_index)
            & np.isfinite(periods)
            & (periods > 0)
        )
        self.period_target = np.where(valid_period, periods, np.nan).astype(
            np.float32
        )
        self.n_points = (
            cache.point_offsets[self.cache_rows + 1]
            - cache.point_offsets[self.cache_rows]
        ).astype(np.int64)
        self.parallax, self.latitude, self.parallax_on, self.latitude_on = transform_side_inputs(
            side_inputs, self.ids, standardisation, use_parallax, use_latitude
        )

    def __len__(self):
        return len(self.ids)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.cache.set_epoch(epoch)

    def __getitem__(self, index):
        index = int(index)
        obj = dict(self.cache[int(self.cache_rows[index])])
        parallax = self.parallax[index].copy()
        latitude = self.latitude[index].copy()
        parallax_on = self.parallax_on[index]
        latitude_on = self.latitude_on[index]
        if self.train:
            worker = get_worker_info()
            worker_seed = worker.seed if worker is not None else 0
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [
                        self.seed,
                        self.epoch,
                        int(self.cache_rows[index]),
                        worker_seed & 0xFFFFFFFF,
                        worker_seed >> 32,
                    ]
                )
            )
            n = len(obj["t"])
            if n > 20:
                keep = max(20, int(np.floor(n * rng.uniform(0.5, 1.0))))
                selected = np.sort(rng.choice(n, size=keep, replace=False))
                for key in ("t", "band", "mag", "err"):
                    obj[key] = np.asarray(obj[key])[selected]
            if rng.random() < self.blank_p:
                parallax[:] = 0
                parallax_on = np.float32(0)
            if rng.random() < self.blank_p:
                latitude[:] = 0
                latitude_on = np.float32(0)
        obj.update(
            target_leaf=self.target_leaf[index],
            target_level2=self.target_level2[index],
            target_level1=self.target_level1[index],
            period_target=self.period_target[index],
            parallax=parallax,
            latitude=latitude,
            parallax_on=parallax_on,
            latitude_on=latitude_on,
            n_points=self.n_points[index],
            field=self.fields[index],
        )
        return obj


def collate_finetune(objects):
    result = source_module("dataset").collate(objects)
    for key in (
        "target_leaf", "target_level2", "target_level1", "n_points", "field"
    ):
        result[key] = torch.tensor(
            [int(obj[key]) for obj in objects], dtype=torch.int64
        )
    for key in ("period_target", "parallax_on", "latitude_on"):
        result[key] = torch.tensor(
            [float(obj[key]) for obj in objects], dtype=torch.float32
        )
    for key in ("parallax", "latitude"):
        result[key] = torch.from_numpy(
            np.stack([obj[key] for obj in objects]).astype(np.float32)
        )
    return result


def seed_worker(worker_id):
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
