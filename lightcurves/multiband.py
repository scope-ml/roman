"""Multi-band light curves of one skycell: var_pipeline.py per filter, then stars matched across filters.

    python lightcurves/multiband.py slim/292p46x59y66 roman_kepler_292p46x59y66.parquet

Links each filter's catalogs into <catdir>/<filter>/ and runs var_pipeline.py there, so every
filter has its own reference visit and zero-point maps. Stars are then matched across filters by
position: filters are taken from the one with the most stars down, a star joins the nearest
object within --match arcsec, and stars left over start new objects. Writes

  out                               one row per object, filter and visit in SCOPE's Rubin DP2
                                    layout (as export_scope.py, plus program), with one
                                    diaObjectId per object across filters
  <catdir>/multiband_stats.parquet  per object: position, number of filters, and the
                                    var_pipeline statistics of each filter (mag_f146, ...)
  <catdir>/multiband_candidates.csv objects that are var_pipeline candidates in at least
                                    --min-bands filters, or whose Lomb-Scargle periods agree
                                    within 1% in at least 3 filters with rms over 2x the floor
                                    in at least 2

Period agreement finds short-period variables that the von Neumann cut misses when visits are
days apart. Periods at the edges of the var_pipeline grid (0.01 and 2 d) do not count, nor periods
below --min-period; dither patterns that repeat every few exposures can give every star the same
spurious period in each filter.
"""
import argparse
import pathlib
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import align  # noqa: E402
from export_scope import FLAG_COLUMNS  # noqa: E402

STATS = ["n", "mag", "rms", "err", "eta", "amp", "period", "power", "rms_excess"]
PERIOD_RANGE = (0.0105, 1.9)  # inside the var_pipeline Lomb-Scargle grid of 0.01-2 d


def period_agreement(periods, min_period=PERIOD_RANGE[0], tol=0.01):
    """Largest number of filters whose periods agree within tol, and their median period."""
    p = periods[np.isfinite(periods) & (periods > max(min_period, PERIOD_RANGE[0])) & (periods < PERIOD_RANGE[1])]
    if len(p) < 2:
        return len(p), np.nan
    close = np.abs(p[:, None] / p[None, :] - 1) < tol
    k = close.sum(1).argmax()
    return int(close[k].sum()), float(np.median(p[close[k]]))


def run_band(catdir, band, files, flux, min_frac, reuse):
    d = catdir / band
    d.mkdir(exist_ok=True)
    for f in files:
        link = d / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    if not (reuse and (d / "lc.npz").exists()):
        with open(d / "var_run.log", "w") as log:
            subprocess.run([sys.executable, "-I", str(HERE / "var_pipeline.py"), str(d), "--flux", flux,
                            "--min-frac", str(min_frac)], check=True, stdout=log, stderr=subprocess.STDOUT)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catdir", type=pathlib.Path, help="skycell folder of *_cat.parquet in several filters")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--flux", default="aper04_flux")
    ap.add_argument("--min-frac", type=float, default=0.4,
                    help="epochs a star needs in a filter, as a fraction of its used visits; dithers put stars in chip gaps")
    ap.add_argument("--match", type=float, default=0.15, help="cross-filter match radius (arcsec)")
    ap.add_argument("--min-bands", type=int, default=2, help="filters in which an object must be a candidate")
    ap.add_argument("--min-period", type=float, default=PERIOD_RANGE[0], help="shortest period (d) that counts for period agreement")
    ap.add_argument("--reuse", action="store_true", help="keep per-filter results already on disk")
    args = ap.parse_args()

    by_band = defaultdict(list)
    for f in sorted(args.catdir.glob("*_cat.parquet")):
        by_band[f.name.removesuffix("_cat.parquet").rsplit("_", 1)[1]].append(f)
    res = {}
    for band in sorted(by_band):
        d = run_band(args.catdir, band, by_band[band], args.flux, args.min_frac, args.reuse)
        res[band] = dict(stats=pd.read_parquet(d / "var_stats.parquet"), lc=np.load(d / "lc.npz"),
                         reg=pd.read_csv(d / "registration.csv", dtype={"visit": str}),
                         cand=set(pd.read_csv(d / "candidates.csv").star))
        print(f"{band}: {len(by_band[band])} visits, {len(res[band]['stats'])} stars", flush=True)

    # Cross-filter match on a tangent plane, filters with the most stars first.
    order = sorted(res, key=lambda b: -len(res[b]["stats"]))
    ra0, dec0 = (res[order[0]]["stats"][c].median() for c in ("ra", "dec"))
    obj_ra, obj_dec, obj_xy = [], [], np.empty((0, 2))
    for band in order:
        st = res[band]["stats"]
        xy = np.column_stack(align.tangent(st.ra.values, st.dec.values, ra0, dec0))
        oid = np.full(len(st), -1)
        if len(obj_xy):
            dist, idx = cKDTree(obj_xy).query(xy, distance_upper_bound=args.match)
            ok = np.isfinite(dist)
            m = pd.DataFrame(dict(i=np.nonzero(ok)[0], o=idx[ok], dist=dist[ok])).sort_values("dist").drop_duplicates("o")
            oid[m.i.values] = m.o.values
        new = np.nonzero(oid < 0)[0]
        oid[new] = len(obj_ra) + np.arange(len(new))
        obj_ra += list(st.ra.values[new])
        obj_dec += list(st.dec.values[new])
        obj_xy = np.vstack([obj_xy, xy[new]])
        st["object"] = oid

    stats = pd.DataFrame(dict(object=np.arange(len(obj_ra)), ra=obj_ra, dec=obj_dec)).set_index("object")
    for band in sorted(res):
        st = res[band]["stats"].set_index("object")
        stats = stats.join(st[STATS].add_suffix(f"_{band}"))
        stats[f"cand_{band}"] = stats.index.isin(st.index[st.star.isin(res[band]["cand"])])
    stats["n_bands"] = stats[[f"mag_{b}" for b in res]].notna().sum(axis=1)
    stats["n_cand"] = stats[[f"cand_{b}" for b in res]].sum(axis=1)
    stats["n_excess"] = (stats[[f"rms_excess_{b}" for b in res]] > 2).sum(axis=1)
    agree = [period_agreement(p, args.min_period) for p in stats[[f"period_{b}" for b in res]].values]
    stats["n_period"], stats["period"] = [a[0] for a in agree], [a[1] for a in agree]
    stats.to_parquet(args.catdir / "multiband_stats.parquet")
    cand = stats[(stats.n_cand >= args.min_bands) | ((stats.n_period >= 3) & (stats.n_excess >= 2))].copy()
    cand["max_rms_excess"] = cand[[f"rms_excess_{b}" for b in res]].max(axis=1)
    cand.sort_values(["n_cand", "n_period", "max_rms_excess"], ascending=False).to_csv(args.catdir / "multiband_candidates.csv")

    # One visit index across filters, in time order.
    regs = pd.concat([r["reg"].assign(band=b) for b, r in res.items()], ignore_index=True)
    regs = regs.sort_values("mjd").reset_index(drop=True)
    gvis = {(b, o): i for i, (b, o) in enumerate(zip(regs.band, regs.obs_id))}
    frames = []
    for band, r in res.items():
        lc, reg = r["lc"], r["reg"]
        if not np.allclose(reg.mjd.values, lc["mjd"]):
            raise ValueError(f"{band}: registration.csv and lc.npz list visits in different orders")
        obj = r["stats"].set_index("star").object.reindex(lc["star"]).values
        nvis, nstar = lc["flux"].shape
        iv, js = np.repeat(np.arange(nvis), nstar), np.tile(np.arange(nstar), nvis)
        f, e = lc["flux"].ravel(), lc["err"].ravel()
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
        o = obj[js[ok]]
        frames.append(pd.DataFrame({
            "diaObjectId": o.astype(np.int64),
            "visit": np.array([gvis[(band, x)] for x in reg.obs_id.values])[iv[ok]].astype(np.int64),
            "detector": 0,
            "band": band,
            "expMidptMJD": lc["mjd"][iv[ok]],
            "psfFlux": f[ok].astype(np.float64),
            "psfFluxErr": e[ok].astype(np.float64),
            "ra": stats.ra.values[o],
            "dec": stats.dec.values[o],
            "romanVisit": reg.visit.values[iv[ok]],
            "program": reg.obs_id.str[1:6].values[iv[ok]],
            "skycell": args.catdir.name,
        }))
    df = pd.concat(frames, ignore_index=True).sort_values(["diaObjectId", "expMidptMJD"])
    for c in FLAG_COLUMNS:
        df[c] = False
    df.to_parquet(args.out, index=False, compression="zstd")
    print(f"{args.out}: {df.diaObjectId.nunique()} objects in {len(res)} filters, {len(df)} rows, {len(regs)} visits")
    print(f"objects per number of filters: {stats.n_bands.value_counts().sort_index().to_dict()}")
    print(f"{len(cand)} candidates")
    if len(cand):
        print(cand.sort_values(["n_cand", "n_period"], ascending=False)[["ra", "dec", "n_bands", "n_cand", "n_period", "period",
                                                                         "n_excess", "max_rms_excess"]].round(4).to_string())


if __name__ == "__main__":
    main()
