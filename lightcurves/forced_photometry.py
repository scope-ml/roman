"""Forced aperture photometry at the target position of cutouts from access/l2_cutout.py.

    uv run --group images python lightcurves/forced_photometry.py cutouts/AT2026amqr AT2026amqr --radius 2.5

Writes <prefix>_forced.csv (one row per exposure) and <prefix>_forced_visits.csv (median per
visit). The flux is summed within --radius pixels of the target after removing a sigma-clipped
background from 12 to 20 pixels; pixels flagged DO_NOT_USE take the median of their valid
neighbours. It is the flux of everything in the aperture, host galaxy included, and is not
corrected for the light of a point source beyond the aperture, so a transient's flux is the
change from epochs without it.
"""
import argparse
import pathlib
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture, aperture_photometry
from scipy import ndimage

R_IN, R_OUT = 12, 20
# Neighbourhoods of bad pixels that are all bad give NaN medians, which nan_to_num then zeroes.
warnings.filterwarnings("ignore", "All-NaN slice")


def measure(path, radius):
    with fits.open(path) as h:
        p = h[0].header
        sci, err, dq = h["SCI"].data.astype(float), h["ERR"].data.astype(float), h["DQ"].data.astype(np.int64)
    ys, xs = np.indices(sci.shape)
    r = np.hypot(xs - p["XPIX"], ys - p["YPIX"])
    valid = np.isfinite(sci) & ((dq & 1) == 0)
    ann = valid & (r > R_IN) & (r < R_OUT)
    if ann.sum() < 20 or r.min() > 1:
        return None
    _, bkg, bkg_std = sigma_clipped_stats(sci[ann], sigma=3)
    img = np.where(valid, sci - bkg, np.nan)
    bad = ~valid & (r < radius + 2)
    n_bad = int((~valid & (r < radius + 1)).sum())
    if bad.any():
        img[bad] = ndimage.generic_filter(img, np.nanmedian, size=3, mode="nearest")[bad]
    img = np.nan_to_num(img)
    ap = CircularAperture((p["XPIX"], p["YPIX"]), radius)
    flux = aperture_photometry(img, ap, method="exact")["aperture_sum"][0]
    var = aperture_photometry(np.where(valid, err, 0) ** 2, ap, method="exact")["aperture_sum"][0]
    # The background error matters for faint sources on a host: add the annulus scatter over the aperture area.
    var += ap.area * bkg_std ** 2 / ann.sum() * ap.area
    to_ujy = p["PHOTMJSR"] * p["PIXAR_SR"] * 1e12
    return dict(obs_id=p["OBS_ID"], visit=p["OBS_ID"][:20], program=int(p["OBS_ID"][2:6]), filter=p["FILTER"],
                mjd_mid=p["MJD_MID"], exptime=p["EXPTIME"], bad_pixels=n_bad, background_dn_s=bkg,
                flux_ujy=flux * to_ujy, flux_err_ujy=np.sqrt(var) * to_ujy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cutdir", type=pathlib.Path)
    ap.add_argument("prefix")
    ap.add_argument("--radius", type=float, default=2.5, help="aperture radius in pixels (0.11\" each)")
    args = ap.parse_args()
    rows = [m for f in sorted(args.cutdir.glob("*.fits")) if (m := measure(f, args.radius))]
    d = pd.DataFrame(rows).sort_values("mjd_mid", ignore_index=True)
    d.to_csv(f"{args.prefix}_forced.csv", index=False)
    v = d.groupby(["visit", "filter"]).agg(program=("program", "first"), mjd=("mjd_mid", "mean"), n=("flux_ujy", "size"),
                                           flux_ujy=("flux_ujy", "median"), scatter=("flux_ujy", "std"),
                                           err_single=("flux_err_ujy", "median")).reset_index()
    # Standard error of the median from the scatter between exposures, floored at the propagated error,
    # since the scatter of two or three exposures can be small by chance.
    v["flux_err_ujy"] = np.fmax(1.2533 * v.scatter.fillna(0) / np.sqrt(v.n), v.err_single / np.sqrt(v.n))
    v.drop(columns=["scatter", "err_single"]).sort_values("mjd").to_csv(f"{args.prefix}_forced_visits.csv", index=False)
    print(f"{args.prefix}: {len(d)} exposures, {len(v)} visits in {d['filter'].nunique()} filters")


if __name__ == "__main__":
    main()
