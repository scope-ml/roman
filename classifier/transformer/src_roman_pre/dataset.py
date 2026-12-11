# dataset.py
from glob import glob
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


BANDS = ("f062", "f087", "f106", "f129", "f146", "f158", "f184", "f213")  # Roman WFI filters
SIDE_DIM = 2 * (len(BANDS) - 1) + 1  # colours, missing-colour flags, log amplitude = 15
PERIOD_COLUMN = re.compile(r"period_(?:[1-9]|[1-4][0-9]|50)_(?:LS|CE|AOV|FPW|MHF|MCA)$")


def _filter_points(mjd, band, mag, spike_floor, min_cadence_minutes):
    """Return a mask after per-band spike filtering, then cadence filtering."""
    keep = np.ones(len(mjd), dtype=bool)

    for band_index in np.unique(band):
        indices = np.flatnonzero(band == band_index).tolist()

        if spike_floor is not None and len(indices) >= 3:
            survivors = indices.copy()
            position = 1
            while position < len(survivors) - 1:
                left, center, right = survivors[position - 1 : position + 2]
                local_median = np.median((mag[left], mag[center], mag[right]))
                if abs(mag[center] - local_median) > spike_floor:
                    survivors.pop(position)
                else:
                    position += 1

            if len(survivors) >= 2:
                remove_first = (
                    abs(mag[survivors[0]] - mag[survivors[1]]) > spike_floor
                )
                remove_last = (
                    abs(mag[survivors[-1]] - mag[survivors[-2]]) > spike_floor
                )
                if remove_first:
                    survivors.pop(0)
                if remove_last:
                    survivors.pop()

            keep[indices] = False
            keep[survivors] = True

        if min_cadence_minutes is not None and min_cadence_minutes > 0:
            cadence_days = min_cadence_minutes / 1440.0
            surviving = np.flatnonzero(keep & (band == band_index))
            if len(surviving):
                last_kept = surviving[0]
                for current in surviving[1:]:
                    if mjd[current] - mjd[last_kept] < cadence_days:
                        keep[current] = False
                    else:
                        last_kept = current

    return keep


def build_object(
    lc_rows,
    cand_row,
    min_points=20,
    *,
    spike_floor=1.0,
    min_cadence_minutes=5.0,
    mag_transform="asinh",
    scale_kind="mad",
    period_merge="resolution",
):
    """Build one object from its light-curve rows and candidate-period row."""
    if mag_transform not in ("asinh", None):
        raise ValueError("mag_transform must be 'asinh' or None")
    if scale_kind not in ("mad", "std", "none"):
        raise ValueError("scale_kind must be 'mad', 'std' or 'none'")
    if scale_kind == "none" and mag_transform == "asinh":
        raise ValueError("scale_kind 'none' requires mag_transform=None")
    if period_merge not in ("resolution", "exact"):
        raise ValueError("period_merge must be 'resolution' or 'exact'")
    if len(lc_rows) == 0:
        return None

    band = pd.Categorical(lc_rows["band"], categories=BANDS).codes.astype(np.int64)
    if np.any(band < 0):
        raise ValueError("Light curve contains an unknown band")

    mjd = lc_rows["mjd"].to_numpy(dtype=np.float64)
    raw_mag = lc_rows["mag"].to_numpy(dtype=np.float64)
    raw_err = (lc_rows["err"].to_numpy(dtype=np.float64) if "err" in lc_rows
               else np.zeros(len(mjd), dtype=np.float64))
    order = np.argsort(mjd, kind="stable")
    mjd, band, raw_mag, raw_err = mjd[order], band[order], raw_mag[order], raw_err[order]

    keep = _filter_points(
        mjd, band, raw_mag, spike_floor, min_cadence_minutes
    )
    mjd, band, raw_mag, raw_err = mjd[keep], band[keep], raw_mag[keep], raw_err[keep]
    if len(mjd) < min_points or len(mjd) == 0:
        return None

    t = mjd - mjd[0]
    baseline = float(t[-1])
    centered = raw_mag.copy()
    band_medians = np.zeros(len(BANDS), dtype=np.float64)
    band_present = np.zeros(len(BANDS), dtype=bool)
    for band_index in np.unique(band):
        selected = band == band_index
        median = np.median(raw_mag[selected])
        centered[selected] -= median
        band_medians[band_index] = median
        band_present[band_index] = True

    if scale_kind == "mad":
        scale = max(1.4826 * np.median(np.abs(centered)), 1e-3)
    elif scale_kind == "std":
        scale = max(np.std(centered), 1e-3)
    else:
        scale = 1.0
    normalized_mag = centered / scale
    if mag_transform == "asinh":
        normalized_mag = np.arcsinh(normalized_mag)

    n_colours = len(BANDS) - 1
    side = np.zeros(SIDE_DIM, dtype=np.float32)
    colour_present = band_present[:-1] & band_present[1:]
    side[:n_colours] = np.where(
        colour_present, band_medians[:-1] - band_medians[1:], 0.0
    )
    side[n_colours:2 * n_colours] = ~colour_present
    side[2 * n_colours] = np.log10(scale)

    if hasattr(cand_row, "items"):
        values = [
            value for name, value in cand_row.items()
            if PERIOD_COLUMN.fullmatch(str(name))
        ]
    else:
        values = cand_row

    periods = np.asarray(values, dtype=np.float64)
    periods = periods[np.isfinite(periods) & (periods > 0)]
    if len(periods) == 0:
        return None

    if period_merge == "exact":
        # Remove only identical periods (as stored, float32); keep every other candidate, ordered
        # by increasing frequency like the resolution rule.
        periods = np.unique(periods.astype(np.float32))[::-1].copy()
    else:
        # Merge candidates closer than half a frequency-resolution element (0.5 / baseline),
        # keeping the lowest frequency of each group.
        frequencies = np.sort(1.0 / periods)
        resolution = 0.5 / max(baseline, 1.0)
        kept = [frequencies[0]]
        for frequency in frequencies[1:]:
            if frequency - kept[-1] > resolution:
                kept.append(frequency)
        periods = (1.0 / np.asarray(kept)).astype(np.float32)
    return {
        "t": t.astype(np.float32),
        "band": band,
        "mag": normalized_mag.astype(np.float32),
        "err": (raw_err / scale).astype(np.float32),
        "baseline": np.float32(baseline),
        "periods": periods,
        "cycles": (baseline / periods).astype(np.float32),
        "id": np.int64(lc_rows["diaObjectId"].iloc[0]),
        "side": side,
    }


def _light_curve_paths(lc_paths):
    if isinstance(lc_paths, (str, Path)):
        lc_paths = [lc_paths]
    paths = []
    for entry in lc_paths:
        entry = str(entry)
        if any(character in entry for character in "*?["):
            paths.extend(Path(path) for path in sorted(glob(entry)))
        elif Path(entry).is_dir():
            paths.extend(sorted(Path(entry).glob("*.parquet")))
        else:
            paths.append(Path(entry))
    return paths


class LightCurveDataset(Dataset):
    def __init__(
        self,
        lc_paths,
        cands_path,
        max_points=1024,
        max_periods=256,
        min_points=20,
        train=True,
        seed=0,
        *,
        spike_floor=1.0,
        min_cadence_minutes=5.0,
        mag_transform="asinh",
        scale_kind="mad",
        period_merge="resolution",
    ):
        if max_points < 1 or max_periods < 1 or min_points < 1:
            raise ValueError("max_points, max_periods, and min_points must be positive")
        if mag_transform not in ("asinh", None):
            raise ValueError("mag_transform must be 'asinh' or None")
        if scale_kind not in ("mad", "std", "none"):
            raise ValueError("scale_kind must be 'mad', 'std' or 'none'")
        if scale_kind == "none" and mag_transform == "asinh":
            raise ValueError("scale_kind 'none' requires mag_transform=None")

        self.max_points = max_points
        self.max_periods = max_periods
        self.train = train
        self.seed = seed
        self.mag_transform = mag_transform
        self.scale_kind = scale_kind
        self.period_merge = period_merge
        self.epoch = 0
        self.objects = []

        candidates = pd.read_parquet(cands_path)
        period_columns = [
            column for column in candidates.columns
            if PERIOD_COLUMN.fullmatch(str(column))
        ]
        candidate_rows = {
            int(object_id): values
            for object_id, values in zip(
                candidates["_id"].to_numpy(),
                candidates[period_columns].to_numpy(dtype=np.float64),
            )
        }

        for path in _light_curve_paths(lc_paths):
            frame = pd.read_parquet(
                path, columns=["diaObjectId", "mjd", "band", "mag"]
            )
            for object_id, rows in frame.groupby("diaObjectId", sort=False):
                candidate_row = candidate_rows.get(int(object_id))
                if candidate_row is None:
                    continue
                obj = build_object(
                    rows,
                    candidate_row,
                    min_points=min_points,
                    spike_floor=spike_floor,
                    min_cadence_minutes=min_cadence_minutes,
                    mag_transform=mag_transform,
                    scale_kind=scale_kind,
                    period_merge=period_merge,
                )
                if obj is not None:
                    self.objects.append(obj)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        obj = self.objects[index]
        point_count = len(obj["t"])
        period_count = len(obj["periods"])

        if self.train:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, self.epoch, index])
            )
            point_indices = np.sort(
                rng.choice(
                    point_count,
                    size=min(point_count, self.max_points),
                    replace=False,
                )
            )
            period_indices = np.sort(
                rng.choice(
                    period_count,
                    size=min(period_count, self.max_periods),
                    replace=False,
                )
            )
        else:
            point_indices = (
                np.linspace(
                    0, point_count - 1, self.max_points, dtype=np.int64
                )
                if point_count > self.max_points
                else np.arange(point_count)
            )
            period_indices = np.arange(min(period_count, self.max_periods))

        return {
            "t": obj["t"][point_indices],
            "band": obj["band"][point_indices],
            "mag": obj["mag"][point_indices],
            "baseline": obj["baseline"],
            "periods": obj["periods"][period_indices],
            "cycles": obj["cycles"][period_indices],
            "id": obj["id"],
            "side": obj["side"],
        }


def collate(batch):
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    batch_size = len(batch)
    max_points = max(len(obj["t"]) for obj in batch)
    max_periods = max(len(obj["periods"]) for obj in batch)

    result = {
        "t": torch.zeros((batch_size, max_points), dtype=torch.float32),
        "band": torch.zeros((batch_size, max_points), dtype=torch.int64),
        "mag": torch.zeros((batch_size, max_points), dtype=torch.float32),
        "point_mask": torch.zeros((batch_size, max_points), dtype=torch.bool),
        "periods": torch.ones((batch_size, max_periods), dtype=torch.float32),
        "cycles": torch.zeros((batch_size, max_periods), dtype=torch.float32),
        "period_mask": torch.zeros((batch_size, max_periods), dtype=torch.bool),
        "baseline": torch.empty(batch_size, dtype=torch.float32),
        "id": torch.empty(batch_size, dtype=torch.int64),
        "side": torch.zeros((batch_size, SIDE_DIM), dtype=torch.float32),
        "err": torch.zeros((batch_size, max_points), dtype=torch.float32),
    }

    for row, obj in enumerate(batch):
        n, k = len(obj["t"]), len(obj["periods"])
        result["t"][row, :n] = torch.as_tensor(obj["t"])
        result["band"][row, :n] = torch.as_tensor(obj["band"])
        result["mag"][row, :n] = torch.as_tensor(obj["mag"])
        if "err" in obj:
            result["err"][row, :n] = torch.as_tensor(obj["err"])
        result["point_mask"][row, :n] = True
        result["periods"][row, :k] = torch.as_tensor(obj["periods"])
        result["cycles"][row, :k] = torch.as_tensor(obj["cycles"])
        result["period_mask"][row, :k] = True
        result["baseline"][row] = float(obj["baseline"])
        result["id"][row] = int(obj["id"])
        if "side" in obj:
            result["side"][row] = torch.as_tensor(obj["side"])

    return result


def normalize_batch(batch, hidden=None, eps=1e-3):
    """Normalize magnitudes using each object's visible-point population std."""
    result = dict(batch)
    mag = batch["mag"].float()
    point_mask = batch["point_mask"].bool()
    visible = point_mask if hidden is None else point_mask & ~hidden.bool()

    counts = visible.sum(dim=-1)
    denominator = counts.clamp_min(1).float()
    mean = mag.masked_fill(~visible, 0.0).sum(dim=-1) / denominator
    centered = (mag - mean[:, None]).masked_fill(~visible, 0.0)
    scale = (
        centered.square().sum(dim=-1) / denominator
    ).sqrt().clamp_min(eps)
    scale = torch.where(counts > 0, scale, torch.ones_like(scale))

    result["mag"] = (
        mag / scale[:, None]
    ).masked_fill(~point_mask, 0.0).to(batch["mag"].dtype)
    if "err" in batch:  # errors scaled exactly like the magnitudes
        result["err"] = (
            batch["err"].float() / scale[:, None]
        ).masked_fill(~point_mask, 0.0).to(batch["err"].dtype)
    side = batch["side"].clone()
    side[:, SIDE_DIM - 1] = scale.log10().to(side.dtype)
    result["side"] = side
    return result
