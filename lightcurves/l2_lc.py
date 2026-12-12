"""Light curves from the Roman L2 exposure catalogs of one block of one program.

    python lightcurves/l2_lc.py m_l2.tsv l2 61373.9 61375.0 out/m_b1_wfi02 --dets wfi02

The table is list_catalogs.py --level 2 output and l2/<detector>/<obs_id>_cat.parquet are
fetch_slim.py files; only exposures starting between the two MJDs are read. Stars are those of
the exposure with the most detections plus unmatched detections from four exposures far from it
in the dither pattern. Each exposure's detections are matched to them by sky position after a
shift per detector, so a star keeps its light curve when a dither moves it to another detector,
and each detector of each exposure gets its own zero point. Writes <out>_lc.npz (F, E, D: flux,
error and detector per exposure and star; P, PE: PSF flux and error on the same zero points; mjd), <out>_stats.parquet, <out>_exposures.csv and
<out>_shifts.csv. A 648-exposure detector of dataset M takes about 3 min and 9.5 GB.
"""
import argparse
import concurrent.futures as cf
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ZP = 31.4  # AB zero point of fluxes in nJy
# image_flags bits kept: 1 SATURATED and 2 JUMP_DET, set on nearly every star brighter than
# F146 18 and 20 whose aperture sums still follow the star, and the common bits 12 and 30
ALLOW = (1 << 1) | (1 << 2) | (1 << 12) | (1 << 30)


def project(ra, dec, ra0, dec0):
    """Gnomonic projection in arcsec."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / c
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def read(path, flux, allow):
    cols = ["ra_psf", "dec_psf", flux, flux + "_err", "psf_flux", "psf_flux_err", "psf_flags", "image_flags"]
    try:
        d = pq.read_table(path, columns=cols).to_pandas()
    except Exception:  # an empty catalog holds only image_flags
        return None
    d = d[((d.image_flags & ~allow) == 0) & (d[flux] > 0) & (d[flux + "_err"] > 0) & np.isfinite(d.ra_psf) & np.isfinite(d.dec_psf)]
    return d[["ra_psf", "dec_psf", flux, flux + "_err", "psf_flux", "psf_flux_err"]].to_numpy(np.float64)


def von_neumann(f):
    ok = np.isfinite(f)
    out = np.full(f.shape[1], np.nan)
    for j in range(f.shape[1]):
        x = f[ok[:, j], j]
        if len(x) > 10:
            out[j] = np.mean(np.diff(x) ** 2) / np.var(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("slim", type=pathlib.Path)
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--dets", nargs="*")
    ap.add_argument("--flux", default="aper04_flux")
    ap.add_argument("--allow", type=int, default=ALLOW, help="image_flags bits allowed (default: bits 1, 2, 12 and 30)")
    ap.add_argument("--min-frac", type=float, default=0.5)
    ap.add_argument("--radius", type=float, default=0.1, help="match radius, arcsec")
    args = ap.parse_args()

    t = pd.read_csv(args.tsv, sep="\t", names=["obs_id", "t_min", "t_max", "s_ra", "s_dec"])
    t = t[(t.t_min >= args.t0) & (t.t_min < args.t1)].copy()
    t["det"] = t.obs_id.str.extract(r"_wfi(\d\d)_")[0].astype(int)
    t["exp"] = t.obs_id.str.split("_wfi").str[0] + "_" + t.obs_id.str.split("_").str[1]
    if args.dets:
        t = t[t.det.isin([int(d[3:]) for d in args.dets])]
    t["path"] = [args.slim / f"wfi{d:02d}" / f"{o}_cat.parquet" for o, d in zip(t.obs_id, t.det)]
    t = t[[p.exists() for p in t.path]]
    with cf.ThreadPoolExecutor(10) as ex:
        cats = list(ex.map(lambda p: read(p, args.flux, args.allow), t.path))
    t["cat"] = cats
    t = t[[c is not None and len(c) > 0 for c in t.cat]]
    exps = t.groupby("exp").agg(mjd=("t_min", "mean"), tmax=("t_max", "mean"), n=("cat", lambda c: sum(len(x) for x in c)))
    exps["mjd"] = (exps.mjd + exps.tmax) / 2
    exps = exps.sort_values("mjd")
    exps["i"] = np.arange(len(exps))
    t["i"] = exps.loc[t.exp, "i"].to_numpy()
    allc = np.concatenate(t.cat.to_numpy())
    ra0, dec0 = np.median(allc[:, 0]), np.median(allc[:, 1])
    print(f"{len(exps)} exposures, {len(t)} detector catalogs, centre {ra0:.4f} {dec0:.4f}", flush=True)

    def xy(c):
        return np.column_stack(project(c[:, 0], c[:, 1], ra0, dec0))

    # Star list: the richest exposure plus unmatched detections from four exposures far from it in the dithers
    ref = exps.n.idxmax()
    master = np.concatenate([xy(c) for c in t[t.exp == ref].cat])
    mflux = np.concatenate([c[:, 2] for c in t[t.exp == ref].cat])
    cen = {e: np.median(np.concatenate([xy(c) for c in g.cat]), axis=0) for e, g in t.groupby("exp")}
    off = pd.Series({e: np.hypot(*(cen[e] - cen[ref])) for e in cen}).sort_values()
    picks = off.index[np.linspace(len(off) // 2, len(off) - 1, 4).astype(int)]
    for e in picks:
        p = np.concatenate([xy(c) for c in t[t.exp == e].cat])
        fl = np.concatenate([c[:, 2] for c in t[t.exp == e].cat])
        dist, _ = cKDTree(master).query(p, distance_upper_bound=0.3)
        master = np.vstack([master, p[~np.isfinite(dist)]])
        mflux = np.concatenate([mflux, fl[~np.isfinite(dist)]])
    tree = cKDTree(master)
    ns, ne = len(master), len(exps)
    print(f"{ns} stars in the list (reference {ref})", flush=True)

    F = np.full((ne, ns), np.nan, np.float32)
    E = np.full((ne, ns), np.nan, np.float32)
    D = np.zeros((ne, ns), np.int8)
    P = np.full((ne, ns), np.nan, np.float32)
    PE = np.full((ne, ns), np.nan, np.float32)
    shifts = []
    for r in t.itertuples():
        p = xy(r.cat)
        dist, idx = tree.query(p, distance_upper_bound=0.3)
        ok = np.isfinite(dist)
        if ok.sum() < 20:
            continue
        d0 = np.median(p[ok] - master[idx[ok]], axis=0)  # per-detector shift
        dist, idx = tree.query(p - d0, distance_upper_bound=args.radius)
        # Mutual nearest neighbours only, so a neighbour's detection is never given to a star
        # whose own detection is missing
        _, back = cKDTree(p - d0).query(master[np.clip(idx, 0, ns - 1)])
        ok = np.isfinite(dist) & (back == np.arange(len(p)))
        # Two detections on one star: keep the nearer
        order = np.argsort(-dist[ok])
        ii, jj = np.nonzero(ok)[0][order], idx[ok][order]
        F[r.i, jj], E[r.i, jj], D[r.i, jj], P[r.i, jj], PE[r.i, jj] = r.cat[ii, 2], r.cat[ii, 3], r.det, r.cat[ii, 4], r.cat[ii, 5]
        shifts.append((r.exp, r.det, d0[0], d0[1], ok.sum(), len(p)))
    # Brightest neighbour within 0.5 arcsec, as a ratio to the star, from the reference fluxes
    pairs = tree.query_pairs(0.5, output_type="ndarray")
    crowd = np.zeros(ns)
    np.maximum.at(crowd, pairs[:, 0], mflux[pairs[:, 1]] / mflux[pairs[:, 0]])
    np.maximum.at(crowd, pairs[:, 1], mflux[pairs[:, 0]] / mflux[pairs[:, 1]])
    # Real changes move the aperture and PSF fluxes together. A pixel flipping between two levels
    # moves only the aperture sum, and a deblend that changes with the pointing moves only the PSF
    # flux, so a point whose ratio is 0.25 mag from the star's median ratio is dropped.
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = 2.5 * np.log10(F / np.where(P > 0, P, np.nan))
    off = np.abs(lr - np.nanmedian(lr, axis=0))
    bad = off > 0.25
    inconsistent = bad.mean(axis=0)
    F[bad], E[bad] = np.nan, np.nan
    keep = np.isfinite(F).mean(axis=0) >= args.min_frac
    F, E, D, P, PE = F[:, keep], E[:, keep], D[:, keep], P[:, keep], PE[:, keep]
    master, crowd, inconsistent = master[keep], crowd[keep], inconsistent[keep]
    print(f"{keep.sum()} stars in at least {args.min_frac:.0%} of exposures", flush=True)

    # Zero point per exposure and detector, iterated against each star's median
    zp = np.ones_like(F)
    for _ in range(3):
        g = F / zp
        refl = np.nanmedian(g, axis=0)
        bright = (refl / np.nanmedian(E, axis=0) > 50)
        ratio = F / refl
        for i in range(ne):
            for det in np.unique(D[i][D[i] > 0]):
                s = (D[i] == det) & bright & np.isfinite(ratio[i])
                if s.sum() >= 10:
                    zp[i, D[i] == det] = np.median(ratio[i, s])
                else:
                    zp[i, D[i] == det] = np.nan
    F, E = F / zp, E / zp
    # A neighbour that leaks into the 0.4" aperture by different amounts per exposure leaves the PSF flux clean
    P, PE = np.where(P > 0, P, np.nan) / zp, PE / zp
    med = np.nanmedian(F, axis=0)
    mag = ZP - 2.5 * np.log10(med)
    dm = -2.5 * np.log10(np.clip(F / med, 1e-3, None))
    rob = 1.4826 * np.nanmedian(np.abs(dm - np.nanmedian(dm, axis=0)), axis=0)
    err = np.nanmedian(1.0857 * E / F, axis=0)
    # 10-exposure bins: scatter of bin medians against what white noise would give
    nb = ne // 10
    if nb:
        bins = np.nanmedian(dm[: nb * 10].reshape(nb, 10, -1), axis=1)
        brms = 1.4826 * np.nanmedian(np.abs(bins - np.nanmedian(bins, axis=0)), axis=0)
        bdev = np.nanmax(np.abs(bins - np.nanmedian(bins, axis=0)), axis=0)
    else:
        brms = bdev = np.full(dm.shape[1], np.nan)
    ra, dec = np.zeros(len(master)), np.zeros(len(master))
    # Positions back to the sky (inverse gnomonic)
    x, y = np.radians(master[:, 0] / 3600), np.radians(master[:, 1] / 3600)
    rho = np.hypot(x, y)
    cc = np.arctan(rho)
    d0r, r0r = np.radians(dec0), np.radians(ra0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.degrees(np.arcsin(np.cos(cc) * np.sin(d0r) + np.where(rho > 0, y * np.sin(cc) * np.cos(d0r) / rho, 0)))
        ra = np.degrees(r0r + np.arctan2(x * np.sin(cc), rho * np.cos(d0r) * np.cos(cc) - y * np.sin(d0r) * np.sin(cc)))
    st = pd.DataFrame(dict(star=np.arange(len(master)), ra=ra, dec=dec, n=np.isfinite(F).sum(axis=0), mag=mag, rms=rob, err=err,
                           eta=von_neumann(dm), amp=np.nanpercentile(dm, 95, axis=0) - np.nanpercentile(dm, 5, axis=0),
                           brms=brms, bdev=bdev, crowd=crowd, inconsistent=inconsistent, ndet=[len(np.unique(c[c > 0])) for c in D.T]))
    edges = np.arange(np.floor(st.mag.min() * 4) / 4, st.mag.max() + 0.25, 0.25)
    k = np.digitize(st.mag, edges)
    for col in ["rms", "brms", "eta"]:
        floor = st.groupby(k)[col].transform("median")
        st[col + "_x"] = st[col] / floor
    args.out.parent.mkdir(parents=True, exist_ok=True)
    st.to_parquet(f"{args.out}_stats.parquet")
    exps.drop(columns="tmax").to_csv(f"{args.out}_exposures.csv")
    pd.DataFrame(shifts, columns=["exp", "det", "dx", "dy", "matched", "detected"]).to_csv(f"{args.out}_shifts.csv", index=False)
    np.savez(f"{args.out}_lc.npz", F=F, E=E, D=D, P=P, PE=PE, mjd=exps.mjd.to_numpy())
    print(" mag      n    rms   err   brms  eta")
    for lo in range(int(st.mag.min()), int(st.mag.max()) + 1):
        s = st[(st.mag >= lo) & (st.mag < lo + 1)]
        if len(s):
            print(f" {lo:2d}  {len(s):6d}  {s.rms.median():.4f} {s.err.median():.4f} {s.brms.median():.4f} {s.eta.median():.2f}")


if __name__ == "__main__":
    main()
