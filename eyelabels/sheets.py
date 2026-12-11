"""Draw eye-label sheets: ten stars per sheet, two per row, four panels per star.

    python eyelabels/sheets.py dip|var PICKS BEST_PREFIX RAW_PREFIX NAMES_FILE OUT [--sheets FIRST LAST] [--dpi 50]

PICKS is l2_cuts.py output, BEST_PREFIX the l2_psf.py light curves ({prefix}_b0_lc.npz and _b1_lc.npz) and
RAW_PREFIX the l2_concat.py ones, which hold the aperture (F) and PSF (P) fluxes. NAMES_FILE lists the stars,
one Roman-J name per line, in sheet order. Each block is shown relative to its own median, Nov 17 in blue from
0 h and Nov 29 to 30 in black from 8 h.

dip: light curve with a 9-point running median, a 4 h zoom on the deepest point with the other flux in orange
(aperture for a star on PSF fluxes, PSF otherwise), the fold at the best box-least-squares period over 2.6 to
29 h and the BLS periodogram.
var: light curve, fold at the picks' period with the other flux in orange, fold at twice that period and the
Lomb-Scargle periodogram over 0.5 to 30 cycles per day.

Writes {OUT}_NN.png per sheet and {OUT}.csv with each star's sheet, panel and the values in the titles;
--sheets FIRST LAST (0-based, end excluded) draws part of the list, so several runs can split it, and then
writes {OUT}_{FIRST+1}-{LAST}.csv.
"""
import argparse
import sys

import matplotlib
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares, LombScargle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/fritz")
from post_l2 import roman_name  # noqa: E402

BLS_PERIODS = np.exp(np.linspace(np.log(0.11), np.log(1.2), 5000))


def mags(y):
    ok = np.isfinite(y) & (y > 0)
    return ok, -2.5 * np.log10(np.where(ok, y, np.nan) / np.nanmedian(y[ok]))


def blocks(r, zb, zr):
    """Each block's times, magnitudes and the other flux's times and magnitudes for one star."""
    psf = r.get("flux", "aperture") == "psf"
    out = []
    for b, st in ((0, r.star0), (1, r.star1)):
        if st < 0:
            continue
        ok, m = mags(zb[b]["F"][:, int(st)])
        ok2, m2 = mags(zr[b]["F" if psf else "P"][:, int(st)])
        out.append((b, zb[b]["mjd"][ok], m[ok], zr[b]["mjd"][ok2], m2[ok2]))
    return psf, out


def ylim(axes, m):
    lo, hi = np.nanpercentile(m, [0.5, 99.5])
    pad = 0.2 * (hi - lo) + 0.01
    for a in axes:
        a.set_ylim(hi + pad, lo - pad)
        a.tick_params(labelsize=7)


def dip_star(ax, r, panel, zb, zr, t0):
    psf, bl = blocks(r, zb, zr)
    cols, other = [], []
    for b, t, m, t2, m2 in bl:
        h = (t - t0[b]) * 24 + 8 * b
        sm = pd.Series(m).rolling(9, center=True, min_periods=4).median().to_numpy()
        cols.append((t, m, h, sm, np.full(len(t), b)))
        other.append(((t2 - t0[b]) * 24 + 8 * b, m2))
        ax[0].plot(h, m, ".", ms=2, color="C0" if b == 0 else "k")
        ax[0].plot(h, sm, "r-", lw=0.8)
    t, m, h, sm, c = map(np.concatenate, zip(*cols))
    j = int(np.nanargmax(sm))
    hz = h[j]
    w = np.abs(h - hz) < 2
    ax[1].plot(h[w], m[w], "k.", ms=3)
    for ho, mo in other:
        wo = np.abs(ho - hz) < 2
        ax[1].plot(ho[wo], mo[wo], ".", ms=3, color="orange", alpha=0.7)
    ax[1].plot(h[w], sm[w], "r-", lw=1)
    ax[1].set_title(f"#{panel} zoom at {hz:.1f} h ({'ap' if psf else 'psf'} in orange)", fontsize=11)
    # Eclipses of 0.4 to 2.4 h
    res = BoxLeastSquares(t, m).power(BLS_PERIODS, [0.015, 0.03, 0.06, 0.1], objective="snr")
    i = int(np.argmax(res.power))
    P = BLS_PERIODS[i]
    ph = ((t - res.transit_time[i]) / P + 0.25) % 1
    for b in (0, 1):
        ax[2].plot(ph[c == b], m[c == b], ".", ms=2, color="C0" if b == 0 else "k")
    ax[2].set_title(f"#{panel} BLS fold {P * 24:.2f} h, depth {res.depth[i]:.2f}", fontsize=11)
    ylim(ax[:3], m)
    ax[0].set_title(f"#{panel} F146={r.mag:.1f} dip {r.depth:.2f} {'psf' if psf else 'aperture'}", fontsize=11)
    ax[3].plot(BLS_PERIODS * 24, res.power, "k-", lw=0.7)
    ax[3].set_xscale("log")
    ax[3].axvline(P * 24, color="r", lw=0.8, ls="--")
    ax[3].set_title(f"#{panel} BLS snr vs period (h)", fontsize=11)
    ax[3].tick_params(labelsize=7)
    return dict(depth=r.depth, flux="psf" if psf else "aperture", route=r.route, t_dip_h=round(hz, 2), bls_period_h=round(P * 24, 3),
                bls_depth=round(float(res.depth[i]), 3), bls_snr=round(float(res.power[i]), 1))


def var_star(ax, r, panel, zb, zr, t0):
    psf, bl = blocks(r, zb, zr)
    for b, t, m, _, _ in bl:
        ax[0].plot((t - t0[b]) * 24 + 8 * b, m, ".", ms=2, color="C0" if b == 0 else "k")
    t, m, c, t2, m2 = map(np.concatenate, zip(*[(t, m, np.full(len(t), b), t2, m2) for b, t, m, t2, m2 in bl]))
    fr, pw = LombScargle(t, m).autopower(minimum_frequency=0.5, maximum_frequency=30, samples_per_peak=10)
    P = float(r.period) if r.period == r.period else 1 / fr[np.argmax(pw)]
    for j, per in ((1, P), (2, 2 * P)):
        ph = (t / per) % 1
        for b in (0, 1):
            s = c == b
            ax[j].plot(np.r_[ph[s], ph[s] + 1], np.r_[m[s], m[s]], ".", ms=2, color="C0" if b == 0 else "k")
        ax[j].set_title(f"#{panel} fold {per * 24:.2f} h" + (f" ({'ap' if psf else 'psf'} in orange)" if j == 1 else ""), fontsize=11)
    ph2 = (t2 / P) % 1
    ax[1].plot(np.r_[ph2, ph2 + 1], np.r_[m2, m2], ".", ms=1.5, color="orange", alpha=0.5)
    ylim(ax[:3], m)
    ax[0].set_title(f"#{panel} F146={r.mag:.1f} amp {r.amp:.2f} {'psf' if psf else 'aperture'}", fontsize=11)
    ax[3].plot(24 / fr, pw, "k-", lw=0.7)
    ax[3].set_xscale("log")
    for per, col in ((P, "r"), (2 * P, "b")):
        ax[3].axvline(per * 24, color=col, lw=0.8, ls="--")
    ax[3].set_title(f"#{panel} periodogram (h)", fontsize=11)
    ax[3].tick_params(labelsize=7)
    return dict(amp=round(float(r.amp), 3), flux="psf" if psf else "aperture", route=r.route, period_h=round(P * 24, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["dip", "var"])
    ap.add_argument("picks")
    ap.add_argument("best")
    ap.add_argument("raw")
    ap.add_argument("names")
    ap.add_argument("out")
    ap.add_argument("--sheets", nargs=2, type=int)
    ap.add_argument("--dpi", type=int, default=50)
    args = ap.parse_args()
    p = pd.read_csv(args.picks)
    p.index = [roman_name(a, b) for a, b in zip(p.ra, p.dec)]
    names = open(args.names).read().split()
    zb = [dict(np.load(f"{args.best}_b{b}_lc.npz")) for b in (0, 1)]
    zr = [dict(np.load(f"{args.raw}_b{b}_lc.npz")) for b in (0, 1)]
    t0 = [zb[0]["mjd"].min(), zb[1]["mjd"].min()]
    star = dip_star if args.kind == "dip" else var_star
    nsheet = (len(names) + 9) // 10
    first, last = args.sheets or (0, nsheet)
    last = min(last, nsheet)
    rows = []
    for sheet in range(first, last):
        fig, axs = plt.subplots(5, 8, figsize=(34, 17))
        chunk = names[sheet * 10:(sheet + 1) * 10]
        for k, name in enumerate(chunk):
            r = p.loc[name]
            panel = sheet * 10 + k
            vals = star(axs[k // 2][(k % 2) * 4:(k % 2) * 4 + 4], r, panel, zb, zr, t0)
            rows.append(dict(sheet=sheet + 1, panel=panel, name=name, mag=round(float(r.mag), 2)) | vals)
        for a in axs.flat[len(chunk) * 4:]:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(f"{args.out}_{sheet + 1:02d}.png", dpi=args.dpi)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{args.out}.csv" if (first, last) == (0, nsheet) else f"{args.out}_{first + 1}-{last}.csv", index=False)
    print(len(rows), "plotted on", last - first, "sheets")


if __name__ == "__main__":
    main()
