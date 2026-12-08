"""Diagnostic plots for var_pipeline.py output: scatter vs magnitude, and candidate light curves."""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ZP = 31.4


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catdir", type=pathlib.Path)
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--band", default="F146", help="filter name for the axis labels")
    ap.add_argument("--block-start", type=float, metavar="MJD",
                    help="show only visits after this time in the light-curve panels, in hours "
                         "(dataset M: 61365 for the Nov 29 to 30 block)")
    args = ap.parse_args()
    st = pd.read_parquet(args.catdir / "var_stats.parquet")
    cand = pd.read_csv(args.catdir / "candidates.csv")
    lc = np.load(args.catdir / "lc.npz")
    col = {s: i for i, s in enumerate(lc["star"])}
    mjd = lc["mjd"]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(st.mag, st.rms, s=1, c="0.6", rasterized=True, label="all stars")
    ax[0].plot(st.sort_values("mag").mag, st.sort_values("mag").rms_floor, c="k", lw=1, label="median")
    ax[0].scatter(cand.mag, cand.rms, s=12, c="C3", label="candidates")
    ax[0].set(yscale="log", xlabel=f"{args.band} (AB)", ylabel="robust rms (mag)", ylim=(3e-3, 2))
    ax[0].legend(fontsize=8, markerscale=3)
    ax[1].scatter(st.rms_excess, st.eta, s=1, c="0.6", rasterized=True)
    ax[1].scatter(cand.rms_excess, cand.eta, s=12, c="C3")
    ax[1].set(xscale="log", yscale="log", xlabel="rms / median rms at that magnitude", ylabel="von Neumann η")
    fig.tight_layout()
    fig.savefig(args.catdir / "var_diagnostics.png", dpi=130)

    top = cand.head(args.top)
    n = len(top)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow * 2, ncol, figsize=(4 * ncol, 2.6 * nrow * 2))
    axes = np.atleast_2d(axes)
    for k, r in enumerate(top.itertuples()):
        i = col[r.star]
        f = lc["flux"][:, i]
        ok = np.isfinite(f) & (f > 0)
        m = ZP - 2.5 * np.log10(f[ok])
        a1 = axes[2 * (k // ncol), k % ncol]
        a2 = axes[2 * (k // ncol) + 1, k % ncol]
        if args.block_start is not None:
            sel = mjd[ok] > args.block_start
            t0 = mjd[ok][sel].min()
            a1.plot((mjd[ok][sel] - t0) * 24, m[sel], ".", ms=2, c="C0")
            a1.set_xlabel(f"hours since MJD {t0:.2f}", fontsize=7)
        else:
            t0 = mjd[ok].min()
            a1.plot(mjd[ok] - t0, m, ".", ms=2, c="C0")
            a1.set_xlabel(f"days since MJD {t0:.2f}", fontsize=7)
        a1.invert_yaxis()
        a1.set_title(f"star {r.star}  {args.band} {r.mag:.2f}  RA {r.ra:.5f} Dec {r.dec:.5f}", fontsize=7)
        phase = (mjd[ok] / r.period) % 1
        a2.plot(np.r_[phase, phase + 1], np.r_[m, m], ".", ms=2, c="C1")
        a2.invert_yaxis()
        a2.set_xlabel(f"phase, P = {r.period * 24:.3f} h (LS power {r.power:.2f})", fontsize=7)
        for a in (a1, a2):
            a.tick_params(labelsize=6)
    for k in range(n, nrow * ncol):
        axes[2 * (k // ncol), k % ncol].axis("off")
        axes[2 * (k // ncol) + 1, k % ncol].axis("off")
    fig.tight_layout()
    fig.savefig(args.catdir / "var_candidates.png", dpi=110)
    print("wrote", args.catdir / "var_diagnostics.png", args.catdir / "var_candidates.png")


if __name__ == "__main__":
    main()
