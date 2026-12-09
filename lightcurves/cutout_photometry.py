"""Photometry of a bright, partly saturated point source in cutouts from access/l2_cutout.py.

    uv run --group images python lightcurves/cutout_photometry.py cutouts sn2026ahvu

Writes <prefix>_photometry.csv (one row per exposure) and <prefix>_lightcurve.csv (median per
filter and epoch; an epoch is a run of exposures with no gap over 2 h). The flux is summed within
30 pixels (3.3") after removing a sigma-clipped background from 40 to 60 pixels; isolated bad
pixels take the median of their valid neighbours. Where the core is blank (invalid pixels
connected to the source's pixel: saturated already in the first resultant), the flux is the sum
from 8 to 30 pixels divided by the fraction of the 30-pixel flux that falls there, measured on
complete exposures of the same filter. A filter with no complete exposure takes that fraction
from a straight-line fit against pivot wavelength over the other filters. The fraction varies by
about 8% between epochs, which sets the systematic uncertainty of wing fluxes.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from scipy import ndimage

R_CORE, R_WING, R_AP, R_IN, R_OUT = 4, 8, 30, 40, 60
PIVOT = {"F062": 0.620, "F087": 0.869, "F106": 1.060, "F129": 1.293, "F158": 1.577, "F184": 1.842, "F213": 2.125}

cutdir, prefix = pathlib.Path(sys.argv[1]), sys.argv[2]
rows = []
for path in sorted(cutdir.glob("*.fits")):
    with fits.open(path) as h:
        p = h[0].header
        sci, err, dq = h["SCI"].data.astype(float), h["ERR"].data.astype(float), h["DQ"].data.astype(np.int64)
    row = pd.Series(dict(obs_id=p["OBS_ID"], filter=p["FILTER"], x=p["XPIX"], y=p["YPIX"], mjd_mid=p["MJD_MID"],
                         exptime=p["EXPTIME"], photmjsr=p["PHOTMJSR"], pixar_sr=p["PIXAR_SR"]))
    ys, xs = np.indices(sci.shape)
    r = np.hypot(xs - row.x, ys - row.y)
    valid = np.isfinite(sci) & ((dq & 1) == 0)
    bkg = sigma_clipped_stats(sci[valid & (r > R_IN) & (r < R_OUT)], sigma=3)[1]
    img = np.where(valid, sci - bkg, np.nan)
    yc, xc = int(round(row.y)), int(round(row.x))
    lab, _ = ndimage.label(~valid)
    core = (lab == lab[yc, xc]) if not valid[yc, xc] else np.zeros_like(valid)
    core_blank = int(core.sum())
    # Bad pixels outside the core take the median of their valid 5x5 neighbours.
    med = ndimage.generic_filter(img, np.nanmedian, size=5, mode="nearest")
    fix = ~valid & ~core & (r < R_AP + 2)
    img[fix] = med[fix]
    img = np.nan_to_num(img)
    e2 = np.where(valid, err, 0.0) ** 2
    pos = (row.x, row.y)
    tot = aperture_photometry(img, CircularAperture(pos, R_AP), method="exact")["aperture_sum"][0]
    wing = aperture_photometry(img, CircularAnnulus(pos, R_WING, R_AP), method="exact")["aperture_sum"][0]
    wing_var = aperture_photometry(e2, CircularAnnulus(pos, R_WING, R_AP), method="exact")["aperture_sum"][0]
    tot_var = aperture_photometry(e2, CircularAperture(pos, R_AP), method="exact")["aperture_sum"][0]
    rows.append(dict(obs_id=row.obs_id, filter=row["filter"], mjd_mid=row.mjd_mid, exptime=row.exptime,
                     core_blank_pixels=core_blank, core_saturated_pixels=int((((dq & 2) > 0) & (r < R_CORE)).sum()),
                     direct_dn_s=tot, direct_err_dn_s=np.sqrt(tot_var), wing_dn_s=wing, wing_err_dn_s=np.sqrt(wing_var),
                     background_dn_s=bkg, photmjsr=row.photmjsr, pixar_sr=row.pixar_sr))

d = pd.DataFrame(rows).sort_values("mjd_mid", ignore_index=True)
d.insert(2, "epoch", np.r_[1, 1 + np.cumsum(np.diff(d.mjd_mid.values) > 2 / 24)])
comp = d[d.core_blank_pixels == 0]
frac = (comp.wing_dn_s / comp.direct_dn_s).groupby(comp["filter"]).agg(["median", "std", "size"])
frac_epoch = (comp.wing_dn_s / comp.direct_dn_s).groupby([comp["filter"], comp.epoch]).median().unstack()
lam = np.array([PIVOT[f] for f in frac.index])
slope, icpt = np.polyfit(lam, frac["median"].values, 1)
wing_frac = {f: frac.loc[f, "median"] if f in frac.index else icpt + slope * PIVOT[f] for f in PIVOT}
print("wing fraction (8 to 30 px) by filter and epoch, complete exposures:")
print(frac_epoch.round(4).to_string())
print(f"fit: fraction = {icpt:.4f} + {slope:.4f} x pivot (um); F062 -> {wing_frac['F062']:.4f}")

d["wing_fraction"] = d["filter"].map(wing_frac)
d["method"] = np.where(d.core_blank_pixels == 0, "direct", np.where(d["filter"] == "F062", "wing, fraction from fit", "wing"))
d["flux_dn_s"] = np.where(d.method == "direct", d.direct_dn_s, d.wing_dn_s / d.wing_fraction)
d["flux_err_dn_s"] = np.where(d.method == "direct", d.direct_err_dn_s, d.wing_err_dn_s / d.wing_fraction)
d["sys_pct"] = d.method.map({"direct": 0.0, "wing": 8.0, "wing, fraction from fit": 12.0})
to_ujy = d.photmjsr * d.pixar_sr * 1e12
d["flux_ujy"] = d.flux_dn_s * to_ujy
d["flux_err_ujy"] = d.flux_err_dn_s * to_ujy
d["mag_ab"] = 23.9 - 2.5 * np.log10(d.flux_ujy)
d.to_csv(f"{prefix}_photometry.csv", index=False)

g = d.groupby(["epoch", "filter"])
lc = g.agg(mjd=("mjd_mid", "mean"), n=("flux_ujy", "size"), method=("method", lambda m: ", ".join(sorted(set(m)))),
           flux_ujy=("flux_ujy", "median"), scatter=("flux_ujy", "std"), sys_pct=("sys_pct", "max")).reset_index()
lc["err_ujy"] = lc.scatter / np.sqrt(lc.n)
lc["mag_ab"] = 23.9 - 2.5 * np.log10(lc.flux_ujy)
lc["rms_pct"] = 100 * lc.scatter / lc.flux_ujy
lc.drop(columns="scatter").to_csv(f"{prefix}_lightcurve.csv", index=False)
print(lc[["epoch", "filter", "n", "method", "mag_ab", "rms_pct", "sys_pct"]].round(3).to_string(index=False))
