"""Variable, eclipse and flare candidates from the l2_lc.py output of one block.

    python lightcurves/l2_find.py out/m_b1_wfi02 --pointing m_l2.tsv [--plot 48]

With --pointing (the list_catalogs.py --level 2 table) each star's median is removed in cells of
pointing offset before the search. Bins of 10 consecutive exposures (14 to 20 min); a dip or
flare is two adjacent bins over 6 times the star's binned noise and 0.02 mag, and bins where over
3 times the median fraction of stars trigger are dropped as systematic. A variable has binned
rms over 3 times, and eta below 0.8 times, the median at its magnitude. Writes <prefix>_find.parquet
(all stars), <prefix>_cand.csv (candidates without a brighter star within 0.5") and, unless
--plot 0, a page of the strongest candidates of each kind.
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--plot", type=int, default=48)
    ap.add_argument("--pointing", help="list_catalogs.py --level 2 table, for the dither offsets")
    ap.add_argument("--grid", type=float, default=0.05, help="dither cell, arcsec")
    args = ap.parse_args()
    st = pd.read_parquet(f"{args.prefix}_stats.parquet")
    z = np.load(f"{args.prefix}_lc.npz")
    F, mjd = z["F"], z["mjd"]
    med = np.nanmedian(F, axis=0)
    dm = -2.5 * np.log10(np.clip(F / med, 1e-3, None))
    raw = dm.copy()
    if args.pointing:
        # Faint blends merge or split with the dither position, so each star's median in each
        # cell of pointing offset is removed before the search; eclipses and flares cover few
        # exposures of a cell, and periods unrelated to the dithers average out.
        ex = pd.read_csv(f"{args.prefix}_exposures.csv", index_col=0)
        t = pd.read_csv(args.pointing, sep="\t", names=["obs_id", "t_min", "t_max", "s_ra", "s_dec"])
        t["det"] = t.obs_id.str.split("_").str[2]
        t["exp"] = t.obs_id.str.split("_wfi").str[0] + "_" + t.obs_id.str.split("_").str[1]
        t = t[t.exp.isin(ex.index)]
        c = np.cos(np.radians(t.s_dec.median()))
        t["px"] = t.s_ra * 3600 * c - t.groupby("det").s_ra.transform("median") * 3600 * c
        t["py"] = t.s_dec * 3600 - t.groupby("det").s_dec.transform("median") * 3600
        off = t.groupby("exp")[["px", "py"]].median().loc[ex.index]
        cell = pd.Series(list(zip((off.px / args.grid).round(), (off.py / args.grid).round()))).astype(str)
        codes = pd.factorize(cell)[0]
        print(f"{codes.max() + 1} dither cells, median {np.median(np.bincount(codes)):.0f} exposures each")
        for k in range(codes.max() + 1):
            s_ = codes == k
            if s_.sum() >= 4:
                dm[s_] -= np.nanmedian(dm[s_], axis=0)
    # Single exposures matched to the wrong detection in crowded areas fall 1 to 5 mag below
    # their neighbours in time; a running median over 9 exposures removes them, and keeps
    # eclipses and flares, which last tens of exposures.
    run = pd.DataFrame(dm).rolling(9, center=True, min_periods=4).median().to_numpy()
    rob = 1.4826 * np.nanmedian(np.abs(dm - run), axis=0)
    out = np.abs(dm - run) > np.maximum(5 * rob, 0.1)
    st["dropped"] = out.mean(axis=0)
    dm0 = dm.copy()
    dm[out] = np.nan
    raw[out & (np.abs(raw) > 0.5)] = np.nan
    nb = len(mjd) // 10
    b = np.nanmedian(dm[: nb * 10].reshape(nb, 10, -1), axis=1)
    # Statistics of the detrended light curves, against the median at each magnitude
    st["rms"] = 1.4826 * np.nanmedian(np.abs(dm - np.nanmedian(dm, axis=0)), axis=0)
    st["brms"] = 1.4826 * np.nanmedian(np.abs(b - np.nanmedian(b, axis=0)), axis=0)
    ok = np.isfinite(dm)
    st["eta"] = [np.mean(np.diff(dm[ok[:, j], j]) ** 2) / np.var(dm[ok[:, j], j]) if ok[:, j].sum() > 10 else np.nan
                 for j in range(dm.shape[1])]
    k = np.digitize(st.mag, np.arange(np.floor(st.mag.min() * 4) / 4, st.mag.max() + 0.25, 0.25))
    for col in ["rms", "brms", "eta"]:
        st[col + "_x"] = st[col] / st.groupby(k)[col].transform("median")
    bt = mjd[: nb * 10].reshape(nb, 10).mean(axis=1)
    # The median of n points scatters by about 1.25 sigma / sqrt(n); bins with under 5 points are skipped
    cnt = np.isfinite(F[: nb * 10]).reshape(nb, 10, -1).sum(axis=1)
    sig = np.maximum(1.25 * st.rms.to_numpy() / np.sqrt(np.maximum(cnt, 1)), 0.001)
    zb = np.where(cnt >= 5, b / sig, 0)
    hit_d = (zb > 6) & (b > 0.02)
    hit_f = (zb < -6) & (b < -0.02)
    rate = (hit_d | hit_f).mean(axis=1)
    bad = rate > 3 * np.median(rate) + 0.001
    print(f"{bad.sum()} of {nb} bins dropped as systematic")
    hit_d[bad], hit_f[bad] = False, False
    two_d = hit_d[1:] & hit_d[:-1]
    two_f = hit_f[1:] & hit_f[:-1]
    st["dip"] = two_d.any(axis=0)
    st["flare"] = two_f.any(axis=0)
    st["dip_depth"] = np.nanmax(np.where(hit_d, b, np.nan), axis=0)
    st["flare_amp"] = -np.nanmin(np.where(hit_f, b, np.nan), axis=0)
    st["dip_t"] = np.where(st.dip, bt[np.argmax(np.vstack([two_d, two_d[-1:]]), axis=0)], np.nan)
    st["flare_t"] = np.where(st.flare, bt[np.argmax(np.vstack([two_f, two_f[-1:]]), axis=0)], np.nan)
    # A real eclipse or flare passes through intermediate brightness on the way in or out; a
    # pixel or deblend flipping between two states jumps. Count points between 20% and 80% of the
    # event's extreme bin within one bin of the event.
    edge = np.full(len(st), -1)
    quiet = np.full(len(st), np.nan)
    for j in np.nonzero((st.dip | st.flare).to_numpy())[0]:
        sign = 1 if st.dip.iat[j] else -1
        h = (hit_d if sign == 1 else hit_f)[:, j]
        k = int(np.nanargmax(sign * np.where(h, b[:, j], np.nan)))
        lo, hi = k, k
        while lo > 0 and h[lo - 1]:
            lo -= 1
        while hi < nb - 1 and h[hi + 1]:
            hi += 1
        lo, hi = max(lo - 1, 0) * 10, min(hi + 2, nb) * 10
        x = sign * dm[lo:hi, j]
        ext = sign * b[k, j]
        edge[j] = int(np.sum((x > 0.2 * ext) & (x < 0.8 * ext)))
        # Pixels with several states also jump outside any event
        y = np.delete(dm0[:, j], np.arange(lo, hi))
        quiet[j] = np.nanmean(np.abs(y) > max(5 * rob[j], 0.03))
    st["edge"] = edge
    st["outside"] = quiet
    # Flipping pixels change state every few exposures, so their light curves keep eta near 2;
    # an eclipsing binary has more eclipses outside the window but a low eta
    event_ok = (st.edge >= 10) & (st.eta < 1.5) & ((st.outside < 0.01) | (st.eta < 0.8))
    st["dip"] &= event_ok
    st["flare"] &= event_ok
    st["var"] = (st.brms_x > 3) & (st.eta_x < 0.8) & (st.n > 0.5 * len(mjd)) & (st.dropped < 0.01) & (st.inconsistent < 0.02)
    st["dip_raw"], st["flare_raw"] = two_d.any(axis=0), two_f.any(axis=0)
    st.to_parquet(f"{args.prefix}_find.parquet")
    # A brighter star within 0.5 arcsec shares the aperture and trades detections with the star
    cand = st[(st["var"] | st.dip | st.flare) & (st.crowd < 1)].copy()
    per, pw = [], []
    for j in cand.star:
        ok = np.isfinite(dm[:, j])
        f, p = LombScargle(mjd[ok], dm[ok, j]).autopower(minimum_frequency=1.5, maximum_frequency=200, samples_per_peak=10)
        k = np.argmax(p)
        per.append(1 / f[k])
        pw.append(p[k])
    cand["period"], cand["power"] = per, pw
    cand["kind"] = np.select([cand.flare, cand.dip & ~cand["var"], cand["var"]], ["flare", "dip", "var"], "")
    cand.to_csv(f"{args.prefix}_cand.csv", index=False)
    print(cand.kind.value_counts().to_string())

    for kind in ["dip", "flare", "var"] if args.plot > 0 else []:
        c = cand[cand.kind == kind]
        c = c.sort_values("dip_depth" if kind == "dip" else "flare_amp" if kind == "flare" else "brms_x", ascending=False).head(args.plot)
        if not len(c):
            continue
        ncol = 6
        nrow = int(np.ceil(len(c) / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.3 * nrow), squeeze=False)
        for ax, r in zip(axs.flat, c.itertuples()):
            ax.plot(mjd - np.floor(mjd[0]), raw[:, r.star] * 1000, ".", ms=1.5, color="0.6")
            ax.plot(mjd - np.floor(mjd[0]), dm[:, r.star] * 1000, ".", ms=1.5, color="C0")
            ax.plot(bt - np.floor(mjd[0]), b[:, r.star] * 1000, "-", lw=0.8, color="k")
            ax.invert_yaxis()
            ax.text(0.02, 0.04, f"{r.ra:.5f} {r.dec:+.5f}  m={r.mag:.1f}  P={r.period:.3f}", transform=ax.transAxes, fontsize=6)
            ax.tick_params(labelsize=6)
        for ax in axs.flat[len(c):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(f"{args.prefix}_{kind}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
