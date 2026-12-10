"""Join the per-detector outputs of each block into one prefix per block, keeping stars near candidates.

    python lightcurves/l2_concat.py out/m_b0 out/m_b1 --b0 out/m_b0_wfi??_lc.npz --b1 out/m_b1_wfi??_lc.npz --radius 2.5

A star stays when any block has a candidate within --radius arcsec, so l2_merge.py finds both
blocks' light curves for every candidate. Light curves go on the block's union of exposure times,
and the src column names each star's detector prefix.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def prefixes(paths):
    return sorted({p.rsplit("_", 1)[0] if p.endswith((".npz", ".csv", ".parquet", ".log")) else p for p in paths})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out0")
    ap.add_argument("out1")
    ap.add_argument("--b0", nargs="+", required=True, help="per-detector prefixes (or their files) of the first block")
    ap.add_argument("--b1", nargs="+", required=True, help="the same for the second block")
    ap.add_argument("--radius", type=float, default=2.5, help="arcsec; 2.5 keeps the neighbours l2_blend.py tests")
    a = ap.parse_args()
    groups = [prefixes(a.b0), prefixes(a.b1)]
    cand = pd.concat([pd.read_csv(f"{p}_cand.csv") for g in groups for p in g], ignore_index=True)
    cosd = np.cos(np.radians(cand.dec.median()))
    tree = cKDTree(np.c_[cand.ra * cosd, cand.dec] * 3600)
    for out, g in zip((a.out0, a.out1), groups):
        mjds = [np.load(f"{p}_lc.npz")["mjd"] for p in g]
        # Exposure times agree across detectors to well under a second
        allt = np.unique(np.round(np.concatenate(mjds), 5))
        stats, cands, Fs, Es, Ds, Ps, PEs, off = [], [], [], [], [], [], [], 0
        psf = all("PE" in np.load(f"{p}_lc.npz").files for p in g)
        for p, mjd in zip(g, mjds):
            st = pd.read_parquet(f"{p}_find.parquet")
            near = np.array([len(x) > 0 for x in tree.query_ball_point(np.c_[st.ra * cosd, st.dec] * 3600, a.radius)])
            keep = np.nonzero(near)[0]
            row = np.searchsorted(allt, np.round(mjd, 5))
            z = np.load(f"{p}_lc.npz")
            for M, name in ((Fs, "F"), (Es, "E"), (Ds, "D")) + (((Ps, "P"), (PEs, "PE")) if psf else ()):
                full = np.full((len(allt), len(keep)), np.nan if name != "D" else 0, z[name].dtype)
                full[row] = z[name][:, keep]
                M.append(full)
            new = pd.Series(np.arange(len(keep)) + off, index=keep)
            s = st.iloc[keep].copy()
            s["star"], s["src"] = new.values, p
            stats.append(s)
            c = pd.read_csv(f"{p}_cand.csv")
            c["star"], c["src"] = new.reindex(c.star).values, p
            cands.append(c.dropna(subset=["star"]).astype({"star": int}))
            off += len(keep)
            print(p, len(st), "stars,", len(keep), "kept,", len(c), "candidates")
        stats = pd.concat(stats, ignore_index=True)
        stats.to_parquet(f"{out}_stats.parquet")
        stats.to_parquet(f"{out}_find.parquet")
        pd.concat(cands, ignore_index=True).to_csv(f"{out}_cand.csv", index=False)
        extra = dict(P=np.hstack(Ps), PE=np.hstack(PEs)) if psf else {}
        np.savez(f"{out}_lc.npz", F=np.hstack(Fs), E=np.hstack(Es), D=np.hstack(Ds), mjd=allt, **extra)
        print(out, len(allt), "exposures,", len(stats), "stars")


if __name__ == "__main__":
    main()
