"""Drop candidates whose light curve is a neighbour's variability leaking into the aperture.

    python vetting/l2_blend.py out/m_b1 [--radius 2.5] [--rough 3] [--coherent 6] [--flip 0.08]

Runs on an l2_concat.py prefix after l2_quality.py. Keeps every candidate row in
<prefix>_cand_all.csv with columns blend (row of the neighbour, or -1), blend_r and pass, and
writes the rows that also pass the flip and roughness cuts to <prefix>_cand.csv for l2_merge.py.
The roughness cut fails fast pulsators, eclipses and crowded stars with real large signals, so a star
skips it when it passed l2_find.py's folded-curve test (fold_ok) or when its smoothed amplitude is at
least --coherent times its scatter about a 9-point running median (column coh). On dataset M that
keeps 116 of the 210 unblended rough rows that OGLE-IV lists and 244 of the other 2,701, and adds
157 stars to the picks.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def coherence(f):
    """Amplitude of the 9-point running median over the scatter about it, on the valid points."""
    ok = np.isfinite(f) & (f > 0)
    if ok.sum() < 30:
        return np.nan
    dm = -2.5 * np.log10(f[ok] / np.median(f[ok]))
    sm = pd.Series(dm).rolling(9, center=True, min_periods=4).median().to_numpy()
    res = dm - sm
    scatter = 1.4826 * np.nanmedian(np.abs(res - np.nanmedian(res)))
    return (np.nanpercentile(sm, 99) - np.nanpercentile(sm, 1)) / scatter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--radius", type=float, default=2.5)
    ap.add_argument("--rough", type=float, default=3.0)
    ap.add_argument("--coherent", type=float, default=6.0, help="smoothed amplitude over scatter that skips --rough")
    ap.add_argument("--flip", type=float, default=0.08)
    ap.add_argument("--r-min", type=float, default=0.6, help="correlation that marks a shared signal")
    a = ap.parse_args()
    allp = f"{a.prefix}_cand_all.csv"
    if not os.path.exists(allp):
        os.rename(f"{a.prefix}_cand.csv", allp)
    c = pd.read_csv(allp)
    st = pd.read_parquet(f"{a.prefix}_stats.parquet")
    F = np.load(f"{a.prefix}_lc.npz")["F"]
    dF = F - np.nanmedian(F, axis=0)
    amp = np.nanpercentile(dF, 98, axis=0) - np.nanpercentile(dF, 2, axis=0)
    cosd = np.cos(np.radians(st.dec.median()))
    tree = cKDTree(np.c_[st.ra * cosd, st.dec] * 3600)
    blend, blend_r = np.full(len(c), -1), np.full(len(c), np.nan)
    for j, r in enumerate(c.itertuples()):
        s = int(r.star)
        for n in tree.query_ball_point([r.ra * cosd * 3600, r.dec * 3600], a.radius):
            # Only stars on the same detector share an exposure-by-exposure flux scale
            if n == s or st.src.iat[n] != st.src.iat[s] or not amp[n] > amp[s]:
                continue
            ok = np.isfinite(dF[:, n]) & np.isfinite(dF[:, s])
            if ok.sum() < 50:
                continue
            cc = np.corrcoef(dF[ok, n], dF[ok, s])[0, 1]
            if cc > a.r_min and not cc <= blend_r[j]:
                blend[j], blend_r[j] = n, cc
    c["blend"], c["blend_r"] = blend, blend_r
    event = c.kind != "var"
    fold_ok = c["fold_ok"].fillna(False).astype(bool) if "fold_ok" in c else False
    c["coh"] = [coherence(F[:, int(s)]) for s in c.star]
    c["pass"] = (blend < 0) & ((c.rough_x < a.rough) | fold_ok | (c.coh >= a.coherent)) & (~event | (c.flip < a.flip))
    c.to_csv(allp, index=False)
    c[c["pass"]].to_csv(f"{a.prefix}_cand.csv", index=False)
    print(a.prefix, len(c), "candidates;", (blend >= 0).sum(), "blends;", (c.rough_x >= a.rough).sum(), "rough,",
          ((c.rough_x >= a.rough) & (c.coh >= a.coherent)).sum(), "of them coherent;",
          (event & ~(c.flip < a.flip)).sum(), "flips;", int(c["pass"].sum()), "pass")
    print(c[c["pass"]].kind.value_counts().to_string())


if __name__ == "__main__":
    main()
