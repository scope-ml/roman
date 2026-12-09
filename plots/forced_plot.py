"""Plot forced-photometry light curves of several transients, one panel each.

    uv run python plots/forced_plot.py plots/rapid_transients.csv phot plots/rapid_lightcurves.png

TRANSIENTS is a table with name, field, discovery_jd, discovery_filter and discovery_mag;
PHOTDIR holds <name>_forced_visits.csv from lightcurves/forced_photometry.py.
"""
import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FILTERS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transients", type=pathlib.Path)
    ap.add_argument("photdir", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    args = ap.parse_args()
    t = pd.read_csv(args.transients)
    # Blue to red in wavelength order, spread wide enough that neighbouring filters differ.
    color = dict(zip(FILTERS, plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(FILTERS)))))
    ncol = 4
    nrow = int(np.ceil(len(t) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.1 * nrow), squeeze=False)
    for ax, tr in zip(axes.ravel(), t.itertuples()):
        v = pd.read_csv(args.photdir / f"{tr.name}_forced_visits.csv")
        for f in FILTERS:
            g = v[v["filter"] == f]
            if len(g):
                ax.errorbar(g.mjd, g.flux_ujy, yerr=g.flux_err_ujy, fmt="o", ms=3, color=color[f], label=f, capsize=0, lw=0.8)
        ax.axvline(tr.discovery_jd - 2400000.5, color="0.5", ls=":", lw=1)
        ax.set_title(f"{tr.name} ({tr.field}); discovery {tr.discovery_filter} {tr.discovery_mag:.2f}", fontsize=9)
        ax.set_xlabel("MJD", fontsize=8)
        ax.set_ylabel("aperture flux (µJy)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(t):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=color[f], label=f) for f in FILTERS]
    fig.legend(handles=handles, loc="lower right", ncol=4, fontsize=9, bbox_to_anchor=(0.98, 0.04))
    fig.suptitle("Forced aperture photometry at each position, host light included; dotted line: discovery epoch")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=100)


if __name__ == "__main__":
    main()
