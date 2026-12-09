"""Flip and roughness scores for each candidate of a prefix, written into <prefix>_cand.csv.

    python vetting/l2_quality.py out/m_b1_wfi02 [prefix ...]

flip: for dips and flares, the fraction of points inside the event that sit at baseline (two-level
flips score high, real events near 0). rough_x: scatter about a 9-point running median in units of
the photometric error, over the median of all stars within 0.25 mag (flips and blend noise score high).
"""
import sys

import numpy as np
import pandas as pd


def flip_fraction(x):
    ok = np.isfinite(x)
    if ok.sum() < 30:
        return np.nan
    x = x[ok]
    sm = pd.Series(x).rolling(9, center=True, min_periods=4).median().to_numpy()
    peak = np.nanmax(sm)
    if not peak > 0:
        return np.nan
    inside = sm > 0.4 * peak
    if inside.sum() < 5:
        return np.nan
    return float(np.mean(x[inside] < 0.2 * peak))


def roughness(F, E):
    with np.errstate(invalid="ignore", divide="ignore"):
        dm = -2.5 * np.log10(F / np.nanmedian(F, axis=0))
        sig = np.nanmedian(1.0857 * E / F, axis=0)
    out = np.full(F.shape[1], np.nan)
    for lo in range(0, F.shape[1], 20000):
        d = pd.DataFrame(dm[:, lo:lo + 20000])
        # Running median over the valid points only, so gaps do not widen the window
        res = np.full(d.shape, np.nan)
        for j in range(d.shape[1]):
            v = d.iloc[:, j].dropna()
            if len(v) < 30:
                continue
            r = v - v.rolling(9, center=True, min_periods=4).median()
            res[v.index, j] = r
        out[lo:lo + 20000] = 1.4826 * np.nanmedian(np.abs(res - np.nanmedian(res, axis=0)), axis=0)
    return out / sig


def score(prefix):
    c = pd.read_csv(f"{prefix}_cand.csv")
    z = np.load(f"{prefix}_lc.npz")
    st = pd.read_parquet(f"{prefix}_stats.parquet")
    F, E = z["F"], z["E"]
    rough = roughness(F, E)
    order = np.argsort(st.mag.to_numpy())
    norm = np.empty_like(rough)
    norm[order] = pd.Series(rough[order]).rolling(2001, center=True, min_periods=200).median().to_numpy()
    flip = np.full(len(c), np.nan)
    for j, r in enumerate(c.itertuples()):
        if r.kind != "var":
            f = F[:, int(r.star)]
            dm = -2.5 * np.log10(np.clip(f / np.nanmedian(f), 1e-3, None))
            flip[j] = flip_fraction(dm if r.kind == "dip" else -dm)
    c["flip"] = flip
    c["rough"] = rough[c.star]
    c["rough_x"] = rough[c.star] / norm[c.star]
    c.to_csv(f"{prefix}_cand.csv", index=False)
    print(prefix, len(c), "candidates; rough_x quartiles", np.nanpercentile(c.rough_x, [25, 50, 75]).round(2),
          "; all-star rough median", round(float(np.nanmedian(rough)), 2))


def main():
    for prefix in sys.argv[1:]:
        score(prefix)


if __name__ == "__main__":
    main()
