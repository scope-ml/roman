"""Test whether the dips of variable candidates belong to the stars, using the SCOPE tables.

    uv run python vetting/catalog_checks.py q/scope q/q_stats.parquet vetting/q_vetted.csv q_checks \
        --exclude q/q_candidates.csv

A candidate's dip visits are those where it is more than 0.25 mag below its median in that
filter. For each candidate the script reports:

- the median light curve, at the dip visits, of the 30 nearest stars within 45" that lie within
  0.75 mag of it in F146, appear in at least seven filters, have rms excess below 2 in every
  filter and are not in --exclude, and the fraction of those stars that dip;
- the stars of its skycell that are on average 0.2 mag fainter at its dip visits than at its
  other visits in the same filters;
- the same star in other skycells (within 0.2") and that star's median offset at the dip visits.

With --slim, which holds the visit catalogs as `<skycell>/<filter>/*_cat.parquet`, it also
compares, at dip visits and at others, the candidate's nearest source in each visit catalog:
separation, psf_flags, PSF over 0.4" aperture flux, and the number of sources within 2".
Writes OUT.csv and OUT.png, the candidate and the median of its neighbours.
"""
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import BANDS, DIP, candidates, first_visit, light_curves, separation  # noqa: E402

RADIUS, DMAG, NMAX = 45.0, 0.75, 30
CODIP = 0.2


def ensemble(args, r, me, s, exclude):
    """The candidate's rows joined to the median offset of its constant neighbours at each visit."""
    d = separation(s.ra, s.dec, me.ra, me.dec)
    ok = (d > 1.0) & (d < RADIUS) & (s.n_bands >= 7) & ((s.mag_f146 - me.mag_f146).abs() < DMAG)
    ok &= s[[f"rms_excess_{b}" for b in BANDS]].max(axis=1) < 2.0
    ok &= ~pd.Series(list(zip(s.skycell, s.object)), index=s.index).isin(exclude)
    nb = s[ok].assign(d=d[ok]).nsmallest(NMAX, "d")
    t = light_curves(args.scope_dir, args.prefix, r.skycell, args.program, ids=[r.object] + nb.object.tolist())
    c = t[t.diaObjectId == r.object].set_index(["band", "visit"])
    n = t[t.diaObjectId != r.object]
    ens = n.groupby(["band", "visit"]).dm.agg(ens="median", frac_dip=lambda x: (x > DIP).mean())
    return c.join(ens, how="left"), nb


def co_dippers(t, r, me, dip):
    """Stars of the skycell that also dip at the candidate's dip visits."""
    key = pd.Series(list(zip(t.band, t.visit)), index=t.index).isin(set(dip.index))
    inb = t.band.isin(dip.index.get_level_values("band"))
    sc = t[key].groupby("diaObjectId").dm.agg(["mean", "size"]).join(
        t[inb & ~key].groupby("diaObjectId").dm.mean().rename("other"), how="inner")
    sc = sc[(sc["size"] >= 0.5 * len(dip)) & (sc.index != r.object)]
    hit = sc[sc["mean"] - sc.other > CODIP].join(t.groupby("diaObjectId")[["ra", "dec"]].first())
    return len(hit), int((separation(hit.ra, hit.dec, me.ra, me.dec) < 30).sum())


def duplicates(args, r, me, st, dip):
    """Median offset at the dip visits of the same star in other skycells."""
    d = separation(st.ra, st.dec, me.ra, me.dec)
    out = []
    for u in st[(d < 0.2) & (st.skycell != r.skycell)].itertuples():
        t = light_curves(args.scope_dir, args.prefix, u.skycell, args.program, ids=[u.object]).set_index(["band", "romanVisit"])
        k = dip.reset_index().set_index(["band", "romanVisit"]).index.intersection(t.index)
        out.append(f"{u.skycell}/{u.object}:{t.loc[k, 'dm'].median():.2f}")
    return ";".join(out)


def visit_catalogs(slim, r, me, c, program):
    """Nearest source in each visit catalog, at dip visits and at others."""
    c = c.reset_index().set_index(["band", "romanVisit"])
    rows = []
    for f in sorted((slim / r.skycell).glob(f"*/r{program}_p_v*_cat.parquet")):
        parts = f.name.split("_")
        key = (parts[4], parts[2][1:])
        if key not in c.index:
            continue
        cat = pq.read_table(f, columns=["ra_psf", "dec_psf", "aper04_flux", "psf_flux", "psf_flags"]).to_pandas()
        dd = separation(cat.ra_psf, cat.dec_psf, me.ra, me.dec).to_numpy()
        k = int(np.nanargmin(dd))
        rows.append(dict(dip=c.loc[key, "dm"] > DIP, sep=dd[k], flagged=cat.psf_flags.iloc[k] != 0,
                         ratio=cat.psf_flux.iloc[k] / cat.aper04_flux.iloc[k], within_2=int((dd < 2).sum())))
    o = pd.DataFrame(rows)
    g = o.groupby("dip").median()
    return {f"{col}_{lab}": round(float(g.loc[v, col]), 3) for col in ("sep", "flagged", "ratio", "within_2")
            for v, lab in ((True, "dip"), (False, "other")) if v in g.index}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scope_dir", type=pathlib.Path, help="folder of <prefix>_<skycell>.parquet SCOPE tables")
    ap.add_argument("stats", type=pathlib.Path, help="per-object statistics with skycell and object, such as q_stats.parquet")
    ap.add_argument("candidates", type=pathlib.Path, help="CSV with skycell, object and optionally name")
    ap.add_argument("out", help="output path without extension")
    ap.add_argument("--exclude", type=pathlib.Path, help="CSV of skycell and object kept out of the neighbours")
    ap.add_argument("--slim", type=pathlib.Path, help="folder of visit catalogs, <skycell>/<filter>/*_cat.parquet")
    ap.add_argument("--prefix", default="roman_q", help="SCOPE table prefix")
    ap.add_argument("--program", default="01006")
    args = ap.parse_args()
    st = pd.read_parquet(args.stats)
    exclude = set()
    if args.exclude:
        e = pd.read_csv(args.exclude, dtype={"skycell": str})
        exclude = set(zip(e.skycell, e.object))
    t0 = first_visit(args.scope_dir, args.prefix, args.program)
    rows, panels, skycells = [], [], {}
    for r in candidates(args.candidates).itertuples():
        s = st[st.skycell == r.skycell]
        me = s[s.object == r.object].iloc[0]
        j, nb = ensemble(args, r, me, s, exclude)
        dip = j[j.dm > DIP]
        if r.skycell not in skycells:
            # One whole skycell table in memory at a time.
            skycells = {r.skycell: light_curves(args.scope_dir, args.prefix, r.skycell, args.program,
                                                columns=["diaObjectId", "band", "visit", "psfFlux", "ra", "dec", "program"])}
        n_co, n_co30 = co_dippers(skycells[r.skycell], r, me, dip)
        row = dict(name=r.name, skycell=r.skycell, object=r.object, mag_f146=round(me.mag_f146, 2),
                   dip_visits=len(dip), dip_median=round(dip.dm.median(), 3), neighbours=len(nb),
                   median_sep=round(nb.d.median(), 1), ensemble_at_dip=round(dip.ens.median(), 4),
                   neighbours_dipping=round(dip.frac_dip.median(), 3),
                   ensemble_rms=round(1.4826 * (j.ens - j.ens.median()).abs().median(), 4),
                   co_dippers=n_co, co_dippers_within_30=n_co30, duplicates=duplicates(args, r, me, st, dip))
        if args.slim:
            row |= visit_catalogs(args.slim, r, me, j, args.program)
        rows.append(row)
        panels.append((r, j.reset_index()))
        print(r.name, ", ".join(f"{k} {v}" for k, v in row.items() if k not in ("name", "skycell", "object")), flush=True)
    pd.DataFrame(rows).to_csv(f"{args.out}.csv", index=False)

    color = dict(zip(BANDS, plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(BANDS)))))
    fig, axes = plt.subplots(len(panels), 1, figsize=(16, 2.6 * len(panels)), squeeze=False)
    for ax, (r, j) in zip(axes[:, 0], panels):
        for b, g in j.groupby("band"):
            h = (g.expMidptMJD - t0) * 24
            ax.plot(h, g.dm, ".", ms=4, color=color[b], label=b.upper())
            ax.plot(h, g.ens, "-", lw=1, color="k")
        ax.axhline(0, color="0.7", lw=0.5)
        ax.set_ylim(1.6, -0.6)
        ax.set_ylabel("mag - median")
        ax.set_title(f"{r.name} ({r.skycell}/{r.object}): candidate (points) and median of nearby constant stars (line)",
                     fontsize=9, loc="left")
    axes[0, 0].legend(ncol=8, fontsize=7, loc="lower right")
    axes[-1, 0].set_xlabel(f"hours since the first program {int(args.program)} exposure")
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=80)


if __name__ == "__main__":
    main()
