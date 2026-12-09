"""Variable stars from Roman L3 visit catalogs of one skycell.

Registers every visit to a reference visit, removes a spatial zero-point map per visit,
then computes robust scatter, the von Neumann ratio and a Lomb-Scargle period per star.
Stars are those of the reference visit plus groups of unmatched detections seen in at least
--min-frac of the used visits, so stars in a chip gap of the reference visit are kept. The reference is the visit with the most S/N > 20 detections. A visit is left out when it
matches under --min-match of the median visit or its zero-point scatter is over 3x the median,
which catches defocused and badly guided exposures; registration.csv marks it used=False.
"""

import argparse
import glob
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.timeseries import LombScargle
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import align  # noqa: E402

ZP = 31.4  # AB magnitude of 1 nJy
FLUX = "psf_flux"
COLS = ["ra_psf", "dec_psf", "psf_flux", "psf_flux_err", "psf_flags", "image_flags"]


def read(path):
    cols = COLS + ([FLUX, FLUX + "_err"] if FLUX != "psf_flux" else [])
    schema = pq.read_schema(path)
    md = {k.decode(): v.decode() for k, v in schema.metadata.items()}
    if set(cols) <= set(schema.names):
        d = pq.read_table(path, columns=cols).to_pandas()
    else:
        # A catalog with no detections holds only image_flags.
        d = pd.DataFrame({c: np.array([], float) for c in cols})
    if FLUX != "psf_flux":
        # Downstream code reads psf_flux; it carries the chosen photometry from here on.
        d["psf_flux"], d["psf_flux_err"] = d[FLUX], d[FLUX + "_err"]
    d = d[(d.psf_flags == 0) & (d.image_flags == 0) & (d.psf_flux > 0) & (d.psf_flux_err > 0)]
    mjd = pd.Timestamp(md["roman.meta.coadd_info.time_mean"]).to_julian_date() - 2400000.5
    return d.reset_index(drop=True), mjd


def zp_map(xy, ratio, extent, min_stars=15, stars_per_cell=50):
    """Median flux ratio on a grid of about stars_per_cell stars a cell, sparse cells taking the global median."""
    n = int(np.clip(np.sqrt(len(ratio) / stars_per_cell), 1, 12))
    (x0, x1), (y0, y1) = extent
    ix = np.clip(((xy[:, 0] - x0) / (x1 - x0) * n).astype(int), 0, n - 1)
    iy = np.clip(((xy[:, 1] - y0) / (y1 - y0) * n).astype(int), 0, n - 1)
    glob_med = np.median(ratio)
    grid = np.full((n, n), glob_med)
    cell = ix * n + iy
    for c in np.unique(cell):
        s = cell == c
        if s.sum() >= min_stars:
            grid[c // n, c % n] = np.median(ratio[s])
    return lambda p: grid[np.clip(((p[:, 0] - x0) / (x1 - x0) * n).astype(int), 0, n - 1),
                          np.clip(((p[:, 1] - y0) / (y1 - y0) * n).astype(int), 0, n - 1)]


def nearest(tree, xy, radius):
    """Detections within radius of a star, keeping the nearest when two land on one star."""
    dist, idx = tree.query(xy, distance_upper_bound=radius)
    ok = np.isfinite(dist)
    return pd.DataFrame(dict(i=np.nonzero(ok)[0], star=idx[ok], dist=dist[ok])).sort_values("dist").drop_duplicates("star")


def von_neumann(f):
    return np.mean(np.diff(f) ** 2) / np.var(f) if np.var(f) > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catdir", type=pathlib.Path)
    ap.add_argument("--radius", type=float, default=0.1)
    ap.add_argument("--flux", default="psf_flux", help="flux column, e.g. aper02_flux")
    ap.add_argument("--min-frac", type=float, default=0.7, help="epochs a star needs, as a fraction of used visits")
    ap.add_argument("--min-match", type=float, default=0.3, help="matched stars a visit needs, as a fraction of the median")
    args = ap.parse_args()
    global FLUX
    FLUX = args.flux
    files = sorted(glob.glob(str(args.catdir / "*_cat.parquet")))

    cats = [read(f) for f in files]
    order = np.argsort([m for _, m in cats])
    files, cats = [files[i] for i in order], [cats[i] for i in order]
    iref = int(np.argmax([(d.psf_flux / d.psf_flux_err > 20).sum() for d, _ in cats]))
    ref, _ = cats[iref]
    ra0, dec0 = ref.ra_psf.median(), ref.dec_psf.median()
    rx, ry = align.tangent(ref.ra_psf.values, ref.dec_psf.values, ra0, dec0)
    rxy = np.column_stack([rx, ry])
    rb = np.argsort(-ref.psf_flux.values)[:3000]
    tree = cKDTree(rxy)
    extent = ((rx.min(), rx.max()), (ry.min(), ry.max()))
    nvis = len(files)
    mjd = np.array([m for _, m in cats])

    # Register each visit and fit its zero-point map on the reference stars.
    reg, visits = [], []
    for v, (d, _) in enumerate(cats):
        x, y = align.tangent(d.ra_psf.values, d.dec_psf.values, ra0, dec0)
        xy = np.column_stack([x, y])
        if v != iref:
            b = np.argsort(-d.psf_flux.values)[:3000]
            shift, contrast = align.shift_peak(rxy[rb], xy[b], search=20, bins=200)
            fn, rms, _ = align.fit_affine(xy[b] - shift, rxy[rb])
            xy = fn(xy - shift)
        else:
            shift, contrast, rms = np.zeros(2), np.inf, 0.0
        m = nearest(tree, xy, args.radius)
        f, e = d.psf_flux.values[m.i], d.psf_flux_err.values[m.i]
        good = (f / e > 30) & (ref.psf_flux.values[m.star] / ref.psf_flux_err.values[m.star] > 30)
        ratio = f[good] / ref.psf_flux.values[m.star][good]
        zp_scatter = 1.4826 * np.median(np.abs(ratio / np.median(ratio) - 1)) if good.sum() >= 10 else np.nan
        zp = zp_map(rxy[m.star][good], ratio, extent) if good.sum() >= 10 else None
        visits.append(dict(xy=xy, flux=d.psf_flux.values, err=d.psf_flux_err.values, zp=zp,
                           unmatched=np.setdiff1d(np.arange(len(d)), m.i)))
        name = pathlib.Path(files[v]).name
        reg.append(dict(visit=name[10:24], obs_id=name.removesuffix("_cat.parquet"), mjd=mjd[v],
                        shift_x=shift[0], shift_y=shift[1], contrast=contrast, affine_rms=rms, matched=len(m),
                        zp_scatter=zp_scatter))
    reg = pd.DataFrame(reg)
    others = reg.drop(index=iref)
    reg["used"] = ((reg.matched >= args.min_match * others.matched.median())
                   & ~(reg.zp_scatter > 3 * others.zp_scatter.median()) & np.array([v["zp"] is not None for v in visits]))
    reg.loc[iref, "used"] = True
    reg.to_csv(args.catdir / "registration.csv", index=False)
    used = np.nonzero(reg.used.values)[0]
    nused = len(used)

    # Stars missing from the reference visit (chip gaps, edges) but seen in enough other visits.
    pts = np.vstack([visits[v]["xy"][visits[v]["unmatched"]] for v in used])
    owner = np.concatenate([np.full(len(visits[v]["unmatched"]), v) for v in used])
    ncomp, comp = connected_components(cKDTree(pts).sparse_distance_matrix(cKDTree(pts), args.radius), directed=False)
    groups = pd.DataFrame(dict(comp=comp, visit=owner, x=pts[:, 0], y=pts[:, 1])).groupby("comp")
    extra = groups.agg(nv=("visit", "nunique"), x=("x", "median"), y=("y", "median"))
    extra = extra[extra.nv >= args.min_frac * nused]
    sxy = np.vstack([rxy, extra[["x", "y"]].values])
    star_ra, star_dec = align.untangent(sxy[:, 0], sxy[:, 1], ra0, dec0)
    nstar = len(sxy)

    tree = cKDTree(sxy)
    flux = np.full((nvis, nstar), np.nan, np.float32)
    err = np.full((nvis, nstar), np.nan, np.float32)
    for v in used:
        vis = visits[v]
        m = nearest(tree, vis["xy"], args.radius)
        corr = vis["zp"](vis["xy"][m.i])
        flux[v, m.star], err[v, m.star] = vis["flux"][m.i] / corr, vis["err"][m.i] / corr
    print(f"{nvis} visits ({nvis - nused} left out), {len(ref)} reference stars and {len(extra)} from other visits; "
          f"affine rms median {reg.affine_rms[reg.used].median():.3f}\", matched per visit median "
          f"{int(reg.matched[reg.used].median())}")
    for r in reg[~reg.used].itertuples():
        print(f"  left out {r.obs_id}: matched {r.matched}, zero-point scatter {r.zp_scatter:.3f}")

    nep = np.isfinite(flux).sum(0)
    keep = nep >= args.min_frac * nused
    rows = []
    for s in np.nonzero(keep)[0]:
        ok = np.isfinite(flux[:, s])
        t, f, e = mjd[ok], flux[ok, s].astype(float), err[ok, s].astype(float)
        med = np.median(f)
        rob = 1.4826 * np.median(np.abs(f - med))
        mag = ZP - 2.5 * np.log10(med)
        ls = LombScargle(t, f, e)
        freq, power = ls.autopower(minimum_frequency=1 / 2.0, maximum_frequency=1 / 0.01, samples_per_peak=5)
        k = np.argmax(power)
        rows.append(dict(star=s, ra=star_ra[s], dec=star_dec[s], n=ok.sum(), mag=mag,
                         rms=1.0857 * rob / med, err=1.0857 * np.median(e) / med, eta=von_neumann(f),
                         amp=-2.5 * np.log10(np.percentile(f, 5) / np.percentile(f, 95)),
                         period=1 / freq[k], power=power[k]))
    st = pd.DataFrame(rows)
    bins = pd.cut(st.mag, np.arange(14, 25, 0.25))
    st["rms_floor"] = st.groupby(bins, observed=True).rms.transform("median")
    st["rms_excess"] = st.rms / st.rms_floor
    st.to_parquet(args.catdir / "var_stats.parquet")
    np.savez_compressed(args.catdir / "lc.npz", mjd=mjd, flux=flux[:, keep], err=err[:, keep], star=np.nonzero(keep)[0])

    print(f"{keep.sum()} stars with >= {args.min_frac:.0%} of epochs")
    print(" F146   n      rms floor  quoted err  median eta")
    for lo in np.arange(16, 23, 1.0):
        s = st[(st.mag >= lo) & (st.mag < lo + 1)]
        if len(s):
            print(f" {lo:4.1f} {len(s):6d}   {s.rms.median():.4f}     {s.err.median():.4f}     {s.eta.median():.2f}")
    cand = st[(st.rms_excess > 4) & (st.eta < 0.5) & (st.amp > 0.05)].sort_values("power", ascending=False)
    cand.to_csv(args.catdir / "candidates.csv", index=False)
    print(f"\n{len(cand)} candidates: robust rms > 4x the floor, eta < 0.5, amplitude > 0.05 mag")
    print(cand.head(25)[["star", "ra", "dec", "mag", "rms", "rms_excess", "eta", "amp", "period", "power"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
