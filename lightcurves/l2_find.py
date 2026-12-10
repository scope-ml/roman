"""Variable, eclipse and flare candidates from the l2_lc.py output of one block.

    python lightcurves/l2_find.py out/m_b1_wfi02 --pointing m_l2.tsv [--plot 48]

With --pointing (the list_catalogs.py --level 2 table) each star's median is removed in cells of
pointing offset before the search. Bins of 10 consecutive exposures (14 to 20 min); a dip or
flare is two adjacent bins over 6 times the star's binned noise and 0.02 mag, and bins where over
3 times the median fraction of stars trigger are dropped as systematic. A variable has binned
rms over 3 times, and eta below 0.8 times, the median at its magnitude. A periodic star has
Lomb-Scargle power of at least 0.4 (1 to 60 cycles a day) at a period giving at least two cycles,
and a smoothed amplitude at least 3 times its point-to-point noise, or passes the folded-curve
test (fold_ok): power of at least 0.25, a curve folded at that period whose peak to peak is at
least 18 times its uncertainty and about which the points scatter by at most 1.3 times their
noise, the same curve in both halves of the block when the period is under a quarter of it, and
a period that few other stars on the detector share. Writes <prefix>_find.parquet (all stars),
<prefix>_cand.csv (candidates, leaving out variables, dips and flares with a brighter star within
0.5") and, unless --plot 0, a page of the strongest candidates of each kind.
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def periodogram(mjd, dm, fmin=1.0, fmax=60.0, chunk=400):
    """Peak Lomb-Scargle power and its frequency for each column of dm.

    One grid, spaced by a tenth of the inverse span, for all stars at once; missing points weigh 0.
    The sums leave out the phase offset tau, so the power is within about 8% of astropy's standard
    power at the same frequency.
    """
    tt = mjd - mjd.min()
    freqs = np.arange(fmin, fmax, 0.1 / tt.max())
    w = np.isfinite(dm).astype(float)
    n = w.sum(axis=0)
    y = np.where(w > 0, dm - np.nanmean(dm, axis=0), 0.0)
    norm = np.maximum((y ** 2).sum(axis=0), 1e-12)
    best_p, best_f = np.zeros(dm.shape[1]), np.full(dm.shape[1], np.nan)
    for lo in range(0, len(freqs), chunk):
        fr = freqs[lo:lo + chunk]
        ph = 2 * np.pi * np.outer(fr, tt)
        C, S = np.cos(ph), np.sin(ph)
        p = ((C @ y) ** 2 / np.maximum((C ** 2) @ w, 1) + (S @ y) ** 2 / np.maximum((S ** 2) @ w, 1)) / norm
        i = p.argmax(axis=0)
        pm = p[i, np.arange(p.shape[1])]
        up = pm > best_p
        best_p[up], best_f[up] = pm[up], fr[i[up]]
    best_p[n < 10] = 0
    return best_p, best_f


def fold_stats(mjd, dm, period, nbin=12):
    """Tests of each star's light curve folded at its period (NaN where the period is NaN).

    snr: peak to peak of the phase-binned medians over their scatter, 1.25 sigma / sqrt(n) a bin with
    sigma from point-to-point differences. resid: scatter about the binned curve over sigma, near 1
    for a smooth periodic star and higher for one switching between two levels. halves: correlation
    of the binned curves of the two halves of the block, which a strictly periodic signal repeats.
    """
    n = dm.shape[1]
    snr, resid, halves = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for j in np.nonzero(np.isfinite(period))[0]:
        ok = np.isfinite(dm[:, j])
        t, y = mjd[ok], dm[ok, j]
        if len(t) < 50:
            continue
        sig = max(1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2), 1e-4)
        k = np.minimum((t / period[j] % 1 * nbin).astype(int), nbin - 1)
        cnt = np.bincount(k, minlength=nbin)
        if cnt.min() < 5:
            continue
        med = np.array([np.median(y[k == i]) for i in range(nbin)])
        snr[j] = np.ptp(med) / (1.25 * sig / np.sqrt(np.median(cnt)))
        resid[j] = 1.4826 * np.median(np.abs(y - med[k])) / sig
        first = t < 0.5 * (t.min() + t.max())
        curves = []
        for part in (first, ~first):
            if np.bincount(k[part], minlength=nbin).min() < 3:
                break
            curves.append([np.median(y[part][k[part] == i]) for i in range(nbin)])
        if len(curves) == 2:
            halves[j] = np.corrcoef(curves)[0, 1]
    return snr, resid, halves


def shared_period(freq, power, span, pmin=0.15, width=0.5):
    """True for stars whose peak frequency falls in a bin (width / span wide) that many stars of the
    detector share: systematics of the dither pattern or the detector, not stars."""
    w = width / span
    k = np.floor(freq / w)
    sel = np.isfinite(k) & (power >= pmin)
    if not sel.any():
        return np.zeros(len(freq), bool)
    lo = int(k[sel].min())
    counts = np.bincount((k[sel] - lo).astype(int))
    back = pd.Series(counts).rolling(41, center=True, min_periods=5).median().to_numpy()
    hot = counts > np.maximum(5 * back, 8)
    idx = np.where(np.isfinite(k), k - lo, -1).astype(int)
    inside = (idx >= 0) & (idx < len(counts))
    out = np.zeros(len(freq), bool)
    out[inside] = hot[idx[inside]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--plot", type=int, default=48)
    ap.add_argument("--pointing", help="list_catalogs.py --level 2 table, for the dither offsets")
    ap.add_argument("--grid", type=float, default=0.05, help="dither cell, arcsec")
    ap.add_argument("--fold-power", type=float, default=0.25, help="Lomb-Scargle power for the folded-curve test")
    ap.add_argument("--fold-snr", type=float, default=18.0, help="folded peak to peak over its scatter")
    ap.add_argument("--fold-resid", type=float, default=1.3, help="largest scatter about the folded curve, in sigma")
    ap.add_argument("--fold-halves", type=float, default=0.7,
                    help="smallest correlation of the two halves' folded curves, for periods of up to a quarter of the block")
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
    # Periodic stars of small amplitude fail the binned-rms test, and large-amplitude ones can
    # fail the dropped test at the fast edges of their eclipses. The grid starts at 1 cycle a day
    # so trends peak at periods longer than half the span and fail.
    st["ls_power"], f = periodogram(mjd, dm)
    st["ls_period"] = 1 / f
    sm = pd.DataFrame(dm).rolling(9, center=True, min_periods=4).median()
    st["ls_amp"] = (sm.quantile(0.99) - sm.quantile(0.01)).to_numpy()
    st["ls_noise"] = 1.4826 * np.nanmedian(np.abs(np.diff(dm, axis=0)), axis=0) / np.sqrt(2)
    span = mjd.max() - mjd.min()
    base = (st.ls_period <= span / 2) & (st.n > 0.5 * len(mjd)) & (st.inconsistent < 0.1)
    st["periodic"] = base & (st.ls_power >= 0.4) & (st.ls_amp >= 3 * st.ls_noise)
    # Faint periodic stars reach powers of only 0.25 to 0.4 with amplitudes 2 to 3 times the
    # point-to-point noise; their folded curves are what sets them apart from dither and pixel systematics
    st["shared_period"] = shared_period(f, st.ls_power.to_numpy(), span)
    test = base & (st.ls_power >= args.fold_power)
    st["fold_snr"], st["fold_resid"], st["fold_halves"] = fold_stats(mjd, dm, np.where(test, st.ls_period, np.nan))
    st["fold_ok"] = (test & ~st.shared_period & (st.fold_snr >= args.fold_snr) & (st.fold_resid <= args.fold_resid)
                     & ((st.ls_period > span / 4) | (st.fold_halves >= args.fold_halves)))
    st["periodic"] |= st.fold_ok
    st["dip_raw"], st["flare_raw"] = two_d.any(axis=0), two_f.any(axis=0)
    st.to_parquet(f"{args.prefix}_find.parquet")
    # A brighter star within 0.5 arcsec shares the aperture and trades detections with the star;
    # a periodic star stays, and l2_blend.py drops it if the brighter star carries the signal
    cand = st[((st["var"] | st.dip | st.flare) & (st.crowd < 1)) | st.periodic].copy()
    per, pw = [], []
    for j in cand.star:
        ok = np.isfinite(dm[:, j])
        f, p = LombScargle(mjd[ok], dm[ok, j]).autopower(minimum_frequency=1.5, maximum_frequency=200, samples_per_peak=10)
        k = np.argmax(p)
        per.append(1 / f[k])
        pw.append(p[k])
    cand["period"], cand["power"] = per, pw
    cand["kind"] = np.select([cand.flare, cand.dip & ~cand["var"], cand["var"] | cand.periodic], ["flare", "dip", "var"], "")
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
