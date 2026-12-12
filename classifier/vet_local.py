"""Test classifier picks against the quiet stars around them and against brighter neighbours.

    python classifier/vet_local.py PREDICTIONS STARS_CSV LC_PREFIX STATS_PREFIX NAMES_CSV OUT_CSV

PREDICTIONS is predict.py output (name, pred), STARS_CSV the star table of export_l2_scope.py --all-stars (name, ra,
dec, mag, star0, star1), LC_PREFIX_b{0,1}_lc.npz the light curves it exported and STATS_PREFIX_b{0,1}_stats.parquet
their star rows. NAMES_CSV lists the stars to test (column name).

In each block a star covers, its 31-exposure running median in magnitudes is compared with the median of the same
curves of the stars predict.py calls non-variable within --radius (30") and --dmag (1 mag) of it. A star is shared
when, in the block where its trend (5th to 95th percentile) is largest, that ensemble trend is at least --ens
(0.03 mag) and --ens-frac (0.3) of the star's and the two correlate at --corr (0.9) or more: crowded star clusters
in dataset M drift together on Nov 17 by about 0.06 mag, five times the field's 0.012. A star leaks when a star on
the same detector within --leak-radius (2.5") changes more in flux and correlates with it at r > --leak-r (0.6)
in any block. Stars with fewer than --min-quiet (8) quiet stars around them are marked few_quiet. OUT_CSV has the
numbers per star and pass = not shared, not leaking and not few_quiet.

On the 721 Nov 17-only stars held back for a Lomb-Scargle period near 3.4 h, the longest Atal Agrawal's search
tests on 7.1 h, 152 are shared and 269 leak; they sit where 700 to 760 stars lie within 30", against 185 over the
field. By eye, all 20 of a random 20 shared or leaking stars follow the ensemble or the neighbour, and 20 of a
random 30 passing stars vary on their own, 5 dip only at a block's start or end and 5 are unclear.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def smooth(F, n):
    m = -2.5 * np.log10(F / np.nanmedian(F, axis=0))
    return pd.DataFrame(m).rolling(n, center=True, min_periods=n // 2).median().to_numpy()


def span(x):
    return float(np.nanpercentile(x, 95) - np.nanpercentile(x, 5))


def block_test(b, a, st, quiet, targets):
    """Ensemble and leak numbers for the targets that have block b."""
    key = f"star{b}"
    F = np.load(f"{a.lc_prefix}_b{b}_lc.npz")["F"]
    stats = pd.read_parquet(f"{a.stats_prefix}_b{b}_stats.parquet", columns=["ra", "dec", "src"])
    s = st[st[key] >= 0].reset_index(drop=True)
    dec0 = np.radians(s.dec.mean())
    xy = np.c_[s.ra * np.cos(dec0), s.dec] * 3600
    tree = cKDTree(xy)
    row = {n: i for i, n in enumerate(s.name)}
    q, mag, col = s.name.isin(quiet).to_numpy(), s.mag.to_numpy(), s[key].to_numpy()
    nb, need = {}, set()
    for name in targets:
        if name not in row:
            continue
        i = row[name]
        nb[name] = [j for j in tree.query_ball_point(xy[i], a.radius) if j != i and q[j] and abs(mag[j] - mag[i]) < a.dmag]
        need |= {i, *nb[name]}
    need = sorted(need)
    S = dict(zip(need, smooth(F[:, col[need]], a.smooth).T))

    sxy = np.c_[stats.ra * np.cos(dec0), stats.dec] * 3600
    stree = cKDTree(sxy)
    name_of = dict(zip(col, s.name))
    out = {}
    for name, js in nb.items():
        i = row[name]
        r = dict(n_quiet=len(js), trend=span(S[i]), ens_trend=np.nan, corr=np.nan, leak="", leak_r=np.nan)
        if len(js) >= a.min_quiet:
            e = np.nanmedian(np.array([S[j] for j in js]), axis=0)
            ok = np.isfinite(e) & np.isfinite(S[i])
            r["ens_trend"], r["corr"] = span(e), np.corrcoef(e[ok], S[i][ok])[0, 1]
        c = int(col[i])
        f = F[:, c] - np.nanmedian(F[:, c])
        amp = np.nanpercentile(f, 98) - np.nanpercentile(f, 2)
        for n in stree.query_ball_point(sxy[c], a.leak_radius):
            if n == c or stats.src.iat[n] != stats.src.iat[c]:
                continue
            g = F[:, n] - np.nanmedian(F[:, n])
            if not np.nanpercentile(g, 98) - np.nanpercentile(g, 2) > amp:
                continue
            ok = np.isfinite(f) & np.isfinite(g)
            if ok.sum() < 50:
                continue
            rr = np.corrcoef(f[ok], g[ok])[0, 1]
            if rr > a.leak_r and not rr <= r["leak_r"]:
                r["leak"], r["leak_r"] = name_of.get(n, f"block {b} row {n}"), rr
        out[name] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("stars")
    ap.add_argument("lc_prefix")
    ap.add_argument("stats_prefix")
    ap.add_argument("names")
    ap.add_argument("out")
    ap.add_argument("--radius", type=float, default=30.0)
    ap.add_argument("--dmag", type=float, default=1.0)
    ap.add_argument("--min-quiet", type=int, default=8)
    ap.add_argument("--smooth", type=int, default=31)
    ap.add_argument("--corr", type=float, default=0.9)
    ap.add_argument("--ens", type=float, default=0.03)
    ap.add_argument("--ens-frac", type=float, default=0.3)
    ap.add_argument("--leak-radius", type=float, default=2.5)
    ap.add_argument("--leak-r", type=float, default=0.6)
    a = ap.parse_args()

    pred = pd.read_csv(a.predictions, usecols=["name", "pred"])
    quiet = set(pred.name[pred.pred == "non-variable"])
    st = pd.read_csv(a.stars)
    targets = pd.read_csv(a.names).name.tolist()
    per = {b: block_test(b, a, st, quiet, targets) for b in (0, 1)}
    rows = []
    for name in targets:
        got = {b: per[b][name] for b in (0, 1) if name in per[b]}
        if not got:
            continue
        b = max(got, key=lambda k: got[k]["trend"])
        r = dict(name=name, block=b, **got[b])
        lk = [got[k] for k in got if got[k]["leak"]]
        r["leak"], r["leak_r"] = (lk[0]["leak"], lk[0]["leak_r"]) if lk else ("", np.nan)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["shared"] = (out["corr"] >= a.corr) & (out.ens_trend >= a.ens) & (out.ens_trend >= a.ens_frac * out.trend)
    out["leaks"] = out.leak != ""
    out["few_quiet"] = out.n_quiet < a.min_quiet
    out["pass"] = ~out.shared & ~out.leaks & ~out.few_quiet
    out.round(4).to_csv(a.out, index=False)
    print(len(out), "tested |", int(out.shared.sum()), "shared |", int(out.leaks.sum()), "leak |",
          int(out.few_quiet.sum()), "few quiet stars |", int(out["pass"].sum()), "pass")


if __name__ == "__main__":
    main()
