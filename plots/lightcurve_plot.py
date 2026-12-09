"""Plot a light curve from lightcurves/cutout_photometry.py, with its spectral energy distribution.

    uv run python plots/lightcurve_plot.py plots/sn2026ahvu_lightcurve.csv plots/sn2026ahvu_lightcurve.png \
        --compare plots/sn2026ahvu_atlas.csv --t0 61362.207 --title "SN 2026ahvu"

--compare reads other photometry (columns mjd, band, mag, in AB) to draw beside the Roman points.
"""
import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PIVOT = {"F062": 0.620, "F087": 0.869, "F106": 1.060, "F129": 1.293, "F146": 1.464, "F158": 1.577, "F184": 1.842, "F213": 2.125}
MARKERS = "s^vDP*X"


def mag_err(g):
    # Standard error of the median and the systematic, added in quadrature.
    return np.hypot(2.5 / np.log(10) * g.err_ujy / g.flux_ujy, 2.5 / np.log(10) * g.sys_pct / 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lightcurve", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--compare", type=pathlib.Path)
    ap.add_argument("--t0", type=float, default=0.0, help="MJD subtracted from the time axis")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    lc = pd.read_csv(args.lightcurve)
    filters = [f for f in PIVOT if f in set(lc["filter"])]
    cmap = plt.get_cmap("plasma")
    color = {f: cmap(i / len(filters)) for i, f in enumerate(filters)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for f in filters:
        g = lc[lc["filter"] == f].sort_values("mjd")
        a.errorbar(g.mjd - args.t0, g.mag_ab, yerr=mag_err(g), fmt="o-", color=color[f], label=f"Roman {f}", ms=5, capsize=2)
    if args.compare:
        cmp = pd.read_csv(args.compare)
        for (band, g), m in zip(cmp.groupby("band"), MARKERS):
            a.plot(g.mjd - args.t0, g.mag, m, mfc="none", color="0.4", label=band)
    a.invert_yaxis()
    a.set_xlabel(f"days from MJD {args.t0:.3f}" if args.t0 else "MJD")
    a.set_ylabel("AB magnitude")
    a.legend(ncol=3, fontsize=8)
    a.set_title(f"{args.title} light curve".strip())
    for e, g in lc.groupby("epoch"):
        g = g.assign(lam=g["filter"].map(PIVOT)).sort_values("lam")
        label = f"epoch {e}: {g.mjd.mean() - args.t0:+.1f} d" if args.t0 else f"epoch {e}: MJD {g.mjd.mean():.2f}"
        b.errorbar(g.lam, g.mag_ab, yerr=mag_err(g), fmt="o-", label=label, capsize=2)
    b.invert_yaxis()
    b.set_xlabel("pivot wavelength (µm)")
    b.set_ylabel("AB magnitude")
    b.legend(fontsize=8)
    b.set_title("Roman spectral energy distribution")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)


if __name__ == "__main__":
    main()
