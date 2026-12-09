"""When the variable candidates of a field dip: at each visit, and in each filter's two blocks.

    uv run python vetting/dip_timing.py q/scope q/q_stats.parquet q/q_candidates.csv q_dip_timing.png \
        --registration q/q_registration.csv

Program 1006 observes each filter in one block in each half of its day, split at --split hours
after its first exposure. The script prints, for each filter and half, the candidates that dip
(more than 0.25 mag below their median in that filter) in over 30% of the block's visits, and
the distinct objects, with duplicates across skycells merged within 0.3", that dip in only one
half. A star whose level differs between the halves has its filter median set by the longer
block, so its dip shows in the shorter one; --registration prints the visits per skycell and
the fraction used in each block for that comparison. Plots the fraction of candidates dipping
at each visit, which a bad visit would make stand out.
"""
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import BANDS, DIP, candidates, first_visit, light_curves  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scope_dir", type=pathlib.Path, help="folder of <prefix>_<skycell>.parquet SCOPE tables")
    ap.add_argument("stats", type=pathlib.Path, help="per-object statistics with skycell, object, ra and dec")
    ap.add_argument("candidates", type=pathlib.Path, help="CSV with skycell and object")
    ap.add_argument("out", type=pathlib.Path, help="figure")
    ap.add_argument("--registration", type=pathlib.Path, help="per-visit registration table with skycell, band, mjd and used")
    ap.add_argument("--prefix", default="roman_q", help="SCOPE table prefix")
    ap.add_argument("--program", default="01006")
    ap.add_argument("--split", type=float, default=11.5, help="hours after the first exposure that end the first half")
    args = ap.parse_args()
    c = candidates(args.candidates)
    t0 = first_visit(args.scope_dir, args.prefix, args.program)
    t = pd.concat([light_curves(args.scope_dir, args.prefix, sc, args.program, ids=g.object,
                                columns=["diaObjectId", "band", "romanVisit", "expMidptMJD", "psfFlux", "program"])
                   .assign(skycell=sc) for sc, g in c.groupby("skycell")])
    t["h"] = (t.expMidptMJD - t0) * 24
    t["dip"] = t.dm > DIP
    t["block"] = t.band + "_" + np.where(t.h < args.split, "1", "2")

    per = t.groupby(["skycell", "diaObjectId", "block"]).dip.mean().unstack() > 0.3
    print(f"{t.groupby(['skycell', 'diaObjectId']).ngroups} candidates; dipping in over 30% of a block's visits:")
    print(per.sum().rename("candidates").to_frame().assign(
        band=lambda x: x.index.str[:4], half=lambda x: x.index.str[-1]).pivot(index="band", columns="half",
                                                                              values="candidates").to_string())

    st = pd.read_parquet(args.stats, columns=["skycell", "object", "ra", "dec"])
    halves = pd.DataFrame({k: per[[b for b in per.columns if b.endswith(k)]].sum(axis=1) for k in "12"}).reset_index()
    halves = halves.merge(st, left_on=["skycell", "diaObjectId"], right_on=["skycell", "object"])
    key = (halves.ra * 3600 / 0.3).round().astype(int).astype(str) + "_" + (halves.dec * 3600 / 0.3).round().astype(int).astype(str)
    o = halves.groupby(key)[["1", "2"]].max()
    print(f"{len(o)} distinct objects: {int(((o['1'] > 0) & (o['2'] == 0)).sum())} dip only in the first half, "
          f"{int(((o['2'] > 0) & (o['1'] == 0)).sum())} only in the second, {int(((o['1'] > 0) & (o['2'] > 0)).sum())} in both")

    v = t.groupby("romanVisit").agg(h=("h", "median"), band=("band", "first"), frac=("dip", "mean"), n=("dip", "size"))
    print(f"{len(v)} visits; median fraction dipping {v.frac.median():.3f}; visits above 0.09:")
    print(v[v.frac > 0.09].round(3).to_string())

    if args.registration:
        r = pd.read_csv(args.registration, dtype={"skycell": str})
        r["h"] = (r.mjd - t0) * 24
        r = r[(r.h > -1) & (r.h < 2 * args.split + 2)]
        r["half"] = np.where(r.h < args.split, "1", "2")
        g = r.groupby(["band", "half"]).agg(visits_per_skycell=("used", lambda s: len(s) / r.skycell.nunique()),
                                            used=("used", "mean"))
        print(g.round(2).unstack("half").to_string())

    color = dict(zip(BANDS, plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(BANDS)))))
    fig, ax = plt.subplots(figsize=(14, 4))
    for b, g in v.groupby("band"):
        ax.plot(g.h, g.frac, ".", color=color[b], label=b.upper())
    ax.set_xlabel(f"hours since the first program {int(args.program)} exposure")
    ax.set_ylabel("fraction of candidates dipping")
    ax.legend(ncol=8, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=80)


if __name__ == "__main__":
    main()
