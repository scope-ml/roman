"""Differential aperture photometry of variable candidates in L2 cutouts, against the stars near them.

    uv run python vetting/l2_differential.py q/scope q/q_stats.parquet vetting/q_vetted.csv cutouts q_l2

In each cutout from l2_dip_cutouts.py, sums the flux within 2.5 pixels (0.28") of the candidate
and of each star in STATS 0.7" to 2.2" from it that appears in at least six filters, after
removing a sigma-clipped background from 6 to 9 pixels; an aperture holding a DO_NOT_USE pixel
or off the cutout is left out. The reference is the summed flux of the neighbours measured in an
exposure over the sum of their median fluxes in that filter, so a neighbour missing from one
exposure does not move it. The candidate's magnitude relative to the reference, and the
reference's own magnitude, are zeroed in each filter on the exposures where the catalog has the
candidate within 0.1 mag of its median, so a catalog dip that belongs to the star comes back at
the same depth while the neighbours stay flat. Filters with no such exposure are dropped.
Writes OUT.csv (one row per exposure), OUT_summary.csv and OUT.png.
"""
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.stats import sigma_clipped_stats  # noqa: E402
from astropy.wcs import WCS  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import BANDS, DIP, candidates, first_visit, light_curves, separation  # noqa: E402

R, R_IN, R_OUT = 2.5, 6.0, 9.0
BASE = 0.1  # catalog offset below which an exposure sets the zero point


def aperture(img, xx, yy, x, y):
    r = np.hypot(xx - x, yy - y)
    ann = img[(r >= R_IN) & (r < R_OUT) & np.isfinite(img)]
    ap = r < R
    if ann.size < 20 or not ap.any() or not np.isfinite(img[ap]).all():
        return np.nan
    return float((img[ap] - sigma_clipped_stats(ann, sigma=3)[1]).sum())


def measure(path, me, nb):
    with fits.open(path) as h:
        p = h[0].header
        img = h["SCI"].data.astype(float)
        img[(h["DQ"].data & 1) > 0] = np.nan
        w = WCS(h["SCI"].header)
    yy, xx = np.indices(img.shape)
    fc = aperture(img, xx, yy, *w.world_to_pixel_values(me.ra, me.dec))
    fn = {}
    for s in nb.itertuples():
        x, y = w.world_to_pixel_values(s.ra, s.dec)
        on = R + 1 < x < img.shape[1] - R - 1 and R + 1 < y < img.shape[0] - R - 1
        fn[f"nb{s.Index}"] = aperture(img, xx, yy, x, y) if on else np.nan
    oid = p["OBS_ID"]
    return dict(obs_id=oid, romanVisit=oid[6:20], band=p["FILTER"].lower(), detector=p["DETECTOR"],
                x=p["X0"] + p["XPIX"], y=p["Y0"] + p["YPIX"], mjd=p["MJD_MID"], f_cand=fc, **fn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scope_dir", type=pathlib.Path, help="folder of <prefix>_<skycell>.parquet SCOPE tables")
    ap.add_argument("stats", type=pathlib.Path, help="per-object statistics with skycell, object, ra, dec and n_bands")
    ap.add_argument("candidates", type=pathlib.Path, help="CSV with skycell, object and optionally name")
    ap.add_argument("cutdir", type=pathlib.Path, help="folder of <name>/ cutout folders from l2_dip_cutouts.py")
    ap.add_argument("out", help="output path without extension")
    ap.add_argument("--prefix", default="roman_q", help="SCOPE table prefix")
    ap.add_argument("--program", default="01006")
    args = ap.parse_args()
    st = pd.read_parquet(args.stats, columns=["skycell", "object", "ra", "dec", "n_bands"])
    t0 = first_visit(args.scope_dir, args.prefix, args.program)
    cands = candidates(args.candidates)
    color = dict(zip(BANDS, plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(BANDS)))))
    fig, axes = plt.subplots(len(cands), 1, figsize=(16, 3.3 * len(cands)), squeeze=False)
    rows, summ = [], []
    for ax, r in zip(axes[:, 0], cands.itertuples()):
        me = st[(st.skycell == r.skycell) & (st.object == r.object)].iloc[0]
        d = separation(st.ra, st.dec, me.ra, me.dec)
        nb = st[(d > 0.7) & (d < 2.2) & (st.n_bands >= 6)].drop_duplicates(subset=["ra", "dec"])
        p = pd.DataFrame([measure(f, me, nb) for f in sorted((args.cutdir / r.name).glob("*.fits"))])
        lc = light_curves(args.scope_dir, args.prefix, r.skycell, args.program, ids=[r.object])
        p = p.merge(lc[["romanVisit", "band", "dm"]], on=["romanVisit", "band"], how="inner")
        cols = [c for c in p.columns if c.startswith("nb")]
        f = p[cols]
        med = f.groupby(p.band).transform("median")
        p["ref"] = f.sum(axis=1, min_count=1) / med.where(f.notna()).sum(axis=1, min_count=1)
        p["n_nb"] = f.notna().sum(axis=1)
        p = p.drop(columns=cols)
        p = p[(p.n_nb > 0) & np.isfinite(p.f_cand) & (p.ref > 0)].copy()
        p["diff"] = -2.5 * np.log10((p.f_cand / p.ref).clip(lower=1e-4))
        p["nb"] = -2.5 * np.log10(p.ref)
        base = p.dm < BASE
        p = p[p.band.isin(p.band[base].unique())]
        base = p.dm < BASE
        p["diff"] -= p.band.map(p[base].groupby("band")["diff"].median() - p[base].groupby("band").dm.median())
        p["nb"] -= p.band.map(p[base].groupby("band")["nb"].median())
        p["h"] = (p.mjd - t0) * 24
        p.insert(0, "name", r.name)
        rows.append(p)
        dip = p.dm > DIP
        summ.append(dict(name=r.name, exposures=len(p), neighbours=len(nb), catalog_dip=round(p.dm[dip].median(), 3),
                         l2_dip=round(p["diff"][dip].median(), 3), l2_other=round(p["diff"][~dip].median(), 3),
                         neighbours_dip=round(p.nb[dip].median(), 3), neighbours_other=round(p.nb[~dip].median(), 3),
                         detectors_in_dip=int(p.detector[dip].nunique()), corr=round(np.corrcoef(p.dm, p["diff"])[0, 1], 2)))
        print(", ".join(f"{k} {v}" for k, v in summ[-1].items()), flush=True)
        for b, g in p.groupby("band"):
            ax.plot(g.h, g.dm, "o", ms=4, mfc="none", color=color[b])
            ax.plot(g.h, g["diff"], ".", ms=6, color=color[b], label=b.upper())
            ax.plot(g.h, g.nb + 1.2, "x", ms=3, color=color[b])
        ax.axhline(1.2, color="0.8", lw=0.5)
        ax.invert_yaxis()
        ax.set_ylabel("mag - median")
        ax.legend(ncol=8, fontsize=7, loc="lower right")
        ax.set_title(f"{r.name}: catalog (open), L2 relative to the {len(nb)} stars within 2.2\" (filled), "
                     f"those stars alone + 1.2 (x)", fontsize=9, loc="left")
    axes[-1, 0].set_xlabel(f"hours since the first program {int(args.program)} exposure")
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=70)
    pd.concat(rows).to_csv(f"{args.out}.csv", index=False)
    pd.DataFrame(summ).to_csv(f"{args.out}_summary.csv", index=False)


if __name__ == "__main__":
    main()
