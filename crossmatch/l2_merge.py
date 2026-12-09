"""Join the candidates of two blocks, match them to known variables and plot both blocks.

    python crossmatch/l2_merge.py out/m out/m_b0 out/m_b1 --known ogle_m.csv gaia_m.csv --centre 80.1835 -69.5507 --per-page 0

Candidates within 1" share light through their apertures, so they become one row, the strongest,
with the kinds of every block (dip0+var1: a dip in the first block, a variable in the second) and
the star's row in each block's light curves (star0, star1; -1 where absent). Known-variable tables
are known_variables.py output (id, cat_ra, cat_dec, cat_class, cat_period, radius in arcsec) or
any table with id, ra, dec, type and period, matched within 1". rc is the distance from --centre in
arcmin. Writes <out>.csv and, unless --per-page 0, pages of both blocks' light curves.
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(prefix):
    z = np.load(f"{prefix}_lc.npz")
    return pd.read_parquet(f"{prefix}_stats.parquet"), z["F"], z["mjd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--known", nargs="*", default=[], help="known-variable tables")
    ap.add_argument("--per-page", type=int, default=30, help="rows per plot page; 0 skips the plots")
    ap.add_argument("--centre", type=float, nargs=2, help="field centre for rc, deg (default: median position)")
    args = ap.parse_args()
    blocks = [load(p) for p in args.prefixes]
    cands = []
    for k, p in enumerate(args.prefixes):
        c = pd.read_csv(f"{p}_cand.csv")
        c["block"] = k
        cands.append(c)
    c = pd.concat(cands, ignore_index=True)
    # One row per star: candidates within 1 arcsec share light through their apertures, so the
    # strongest row stands for the group, with the kinds of every block
    cosd = np.cos(np.radians(c.dec.median()))
    xy = np.c_[c.ra * cosd, c.dec] * 3600
    pairs = cKDTree(xy).query_pairs(1.0, output_type="ndarray")
    n = len(c)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    _, lab = connected_components(g, directed=False)
    c["group"] = lab
    c["score"] = c.brms_x.fillna(0) + 10 * (c.kind != "var")
    kinds = c.groupby("group").apply(lambda x: "+".join(f"{r.kind}{r.block}" for r in x.itertuples()))
    u = c.sort_values("score", ascending=False).drop_duplicates("group").copy()
    u["kinds"] = kinds.loc[u.group].to_numpy()
    # Each block's star index for the position
    for k, (st, _, _) in enumerate(blocks):
        d, i = cKDTree(np.c_[st.ra * cosd, st.dec] * 3600).query(np.c_[u.ra * cosd, u.dec] * 3600)
        u[f"star{k}"] = np.where(d < 0.3, i, -1)
    known = []
    for path in args.known:
        k = pd.read_csv(path)
        if "cat_ra" in k:
            known.append(pd.DataFrame(dict(id=k.id, kra=k.cat_ra, kdec=k.cat_dec, ktype=k.cat_class,
                                           kper=k.cat_period, rad=k.radius)))
        else:
            known.append(pd.DataFrame(dict(id=k.id, kra=k.ra, kdec=k.dec, ktype=k.type, kper=k.period, rad=1.0)))
    u["known"], u["known_type"], u["known_period"] = "", "", np.nan
    if known:
        k = pd.concat(known, ignore_index=True)
        t = cKDTree(np.c_[k.kra * cosd, k.kdec] * 3600)
        for j, r in u.iterrows():
            hit = t.query_ball_point([r.ra * cosd * 3600, r.dec * 3600], 1.0)
            hit = [h for h in hit if np.hypot((k.kra[h] - r.ra) * cosd, k.kdec[h] - r.dec) * 3600 <= k.rad[h]]
            if hit:
                u.at[j, "known"] = ";".join(k.id[hit].astype(str))
                u.at[j, "known_type"] = ";".join(k.ktype[hit].astype(str))
                u.at[j, "known_period"] = k.kper[hit].iloc[0]
    ra0, dec0 = args.centre if args.centre else (u.ra.median(), u.dec.median())
    u["rc"] = np.hypot((u.ra - ra0) * cosd, u.dec - dec0) * 60
    u = u.sort_values(["kind", "score"], ascending=[True, False]).reset_index(drop=True)
    u.to_csv(f"{args.out}.csv", index=False)
    print(len(u), "distinct candidates;", (u.known != "").sum(), "known")
    print(u.groupby("kind").size().to_string())

    nb = len(blocks)
    pages = int(np.ceil(len(u) / args.per_page)) if args.per_page > 0 else 0
    for page in range(pages):
        sub = u.iloc[page * args.per_page:(page + 1) * args.per_page]
        fig, axs = plt.subplots(len(sub), nb, figsize=(5 * nb, 1.3 * len(sub)), squeeze=False)
        for row, (j, r) in zip(axs, sub.iterrows()):
            for k, ax in enumerate(row):
                st, F, mjd = blocks[k]
                s = r[f"star{k}"]
                if s >= 0:
                    f = F[:, s]
                    dm = -2.5 * np.log10(np.clip(f / np.nanmedian(f), 1e-3, None)) * 1000
                    ax.plot(mjd - np.floor(mjd[0]), dm, ".", ms=1, color="C0")
                    lo, hi = np.nanpercentile(dm, [0.5, 99.5])
                    pad = 0.15 * (hi - lo) + 5
                    ax.set_ylim(hi + pad, lo - pad)
                ax.tick_params(labelsize=5)
                if k == 0:
                    ax.text(0.01, 0.05, f"{j} {r.ra:.5f} {r.dec:+.5f} m={r.mag:.1f} {r.kinds} P={r.period:.4f} "
                            f"rc={r.rc:.1f}' {r.known} {r.known_type}", transform=ax.transAxes, fontsize=5)
        fig.tight_layout(h_pad=0.1)
        fig.savefig(f"{args.out}_p{page:02d}.png", dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    main()
