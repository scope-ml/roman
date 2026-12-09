"""Cut L2 images around variable candidates over their dips, finding each exposure's detector by trial.

    uv run --group images python vetting/l2_dip_cutouts.py q/scope q/q_stats.parquet vetting/q_vetted.csv cutouts

A visit's level 2 obs_id is r<program><visit>_0001_wfi<NN>_<filter>, so the script needs no
MAST query: it tries all 18 detectors on the first visit of each filter, then each later visit
starting from the detector that held the star before. The windows are the candidate's dips
(more than 0.25 mag below its median in a filter, at least three visits, gaps under 1.5 h
joined) widened by --pad hours, or, where CANDIDATES has a `windows` column, those windows in
hours after the program's first exposure (`-0.2:3.2;16:19.8`). Writes
CUTDIR/<name>/<obs_id>.fits and keeps cutouts already there.
"""
import argparse
import concurrent.futures as cf
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "access"))
from common import DIP, candidates, first_visit, light_curves  # noqa: E402
from l2_cutout import cutout  # noqa: E402

DETECTORS = range(1, 19)


def obs_id(program, visit, band, det):
    return f"r{program}{visit}_0001_wfi{det:02d}_{band}"


def windows(t, t0, pad, gap=1.5):
    h = np.sort(((t.expMidptMJD[t.dm > DIP] - t0) * 24).to_numpy())
    groups = np.split(h, np.nonzero(np.diff(h) > gap)[0] + 1)
    return [(g[0] - pad, g[-1] + pad) for g in groups if len(g) >= 3]


def fetch(oid, ra, dec, half, outdir):
    """True once outdir holds the cutout; False when the star is off this detector or the file is missing."""
    if (outdir / f"{oid}.fits").exists():
        return True
    try:
        _, _, info = cutout(oid, ra, dec, half, outdir)
    except Exception:  # no such file, or a failed read: try the next detector, and a rerun fills the gaps
        return False
    return info is not None and (outdir / f"{oid}.fits").exists()


def run(r, args, t0):
    t = light_curves(args.scope_dir, args.prefix, r.skycell, args.program, ids=[r.object])
    w = ([tuple(map(float, x.split(":"))) for x in r.windows.split(";")]
         if isinstance(getattr(r, "windows", None), str) else windows(t, t0, args.pad))
    v = t[["romanVisit", "band", "expMidptMJD"]].drop_duplicates()
    h = (v.expMidptMJD - t0) * 24
    v = v[np.any([(h > a) & (h < b) for a, b in w], axis=0)].sort_values("expMidptMJD")
    outdir = args.cutdir / r.name
    outdir.mkdir(parents=True, exist_ok=True)
    print(r.name, "windows", ", ".join(f"{a:.2f} to {b:.2f} h" for a, b in w), len(v), "exposures", flush=True)

    def on_disk(visit, band):
        return next((d for d in DETECTORS if (outdir / f"{obs_id(args.program, visit, band, d)}.fits").exists()), None)

    def find(visit, band, order):
        # Look for a cutout already on disk before reading any detector's file on MAST.
        held = on_disk(visit, band)
        if held:
            return held
        return next((d for d in order if fetch(obs_id(args.program, visit, band, d), r.ra, r.dec, args.half, outdir)), None)

    first = {}
    for band, g in v.groupby("band"):
        visit = g.romanVisit.iloc[0]
        first[band] = on_disk(visit, band)
        if first[band] is None:
            with cf.ThreadPoolExecutor(args.workers) as ex:
                ok = list(ex.map(lambda d, visit=visit, band=band:
                                 fetch(obs_id(args.program, visit, band, d), r.ra, r.dec, args.half, outdir), DETECTORS))
            first[band] = next((d for d, k in zip(DETECTORS, ok) if k), None)

    def job(row):
        d0 = first[row.band]
        return find(row.romanVisit, row.band, ([d0] if d0 else []) + [d for d in DETECTORS if d != d0])

    with cf.ThreadPoolExecutor(args.workers) as ex:
        found = list(ex.map(job, v.itertuples()))
    print(r.name, sum(d is not None for d in found), "of", len(v), "exposures cut out", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scope_dir", type=pathlib.Path, help="folder of <prefix>_<skycell>.parquet SCOPE tables")
    ap.add_argument("stats", type=pathlib.Path, help="per-object statistics with skycell, object, ra and dec")
    ap.add_argument("candidates", type=pathlib.Path, help="CSV with skycell, object, optionally name and windows")
    ap.add_argument("cutdir", type=pathlib.Path)
    ap.add_argument("--prefix", default="roman_q", help="SCOPE table prefix")
    ap.add_argument("--program", default="01006")
    ap.add_argument("--pad", type=float, default=0.7, help="hours added to each side of a dip")
    ap.add_argument("--half", type=int, default=24, help="cutout half-width in pixels")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    st = pd.read_parquet(args.stats, columns=["skycell", "object", "ra", "dec"])
    c = candidates(args.candidates).merge(st, on=["skycell", "object"])
    t0 = first_visit(args.scope_dir, args.prefix, args.program)
    for r in c.itertuples():
        run(r, args, t0)


if __name__ == "__main__":
    main()
