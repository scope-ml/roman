"""Write var_pipeline light curves as a SCOPE DP2-style forced-photometry Parquet.

SCOPE's `generate-features-rubin --release dp2` reads one table with a row per
(object, visit): diaObjectId, visit, detector, band, expMidptMJD, psfFlux and
psfFluxErr in nJy, flag columns, ra, dec. Roman visit coadds have no detector,
so detector is 0, and psfFlux holds whichever flux column var_pipeline used.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

FLAG_COLUMNS = [
    "psfFlux_flag",
    "pixelFlags_bad",
    "pixelFlags_cr",
    "pixelFlags_edge",
    "pixelFlags_saturated",
    "pixelFlags_suspect",
    "invalidPsfFlag",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catdir", type=pathlib.Path, help="var_pipeline output directory")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--band", default="f146")
    ap.add_argument("--skycell", default=None, help="defaults to the catdir name")
    ap.add_argument("--stars", type=pathlib.Path, help="CSV with a star column to export only those")
    args = ap.parse_args()

    lc = np.load(args.catdir / "lc.npz")
    reg = pd.read_csv(args.catdir / "registration.csv", dtype={"visit": str})
    if not np.allclose(reg.mjd.values, lc["mjd"]):
        raise ValueError("registration.csv and lc.npz list visits in different orders")
    stats = pd.read_parquet(args.catdir / "var_stats.parquet").set_index("star")

    star = lc["star"]
    cols = np.arange(len(star))
    if args.stars is not None:
        cols = np.nonzero(np.isin(star, pd.read_csv(args.stars).star.values))[0]

    flux, err = lc["flux"][:, cols], lc["err"][:, cols]
    nvis, nstar = flux.shape
    ivis = np.repeat(np.arange(nvis), nstar)
    istar = np.tile(cols, nvis)
    f, e = flux.ravel(), err.ravel()
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)

    s = star[istar[ok]]
    df = pd.DataFrame(
        {
            "diaObjectId": s.astype(np.int64),
            "visit": ivis[ok].astype(np.int64),
            "detector": np.zeros(ok.sum(), dtype=np.int64),
            "band": args.band,
            "expMidptMJD": lc["mjd"][ivis[ok]],
            "psfFlux": f[ok].astype(np.float64),
            "psfFluxErr": e[ok].astype(np.float64),
            "ra": stats.ra.reindex(s).values,
            "dec": stats.dec.reindex(s).values,
            "romanVisit": reg.visit.values[ivis[ok]],
            "skycell": args.skycell or args.catdir.name,
        }
    )
    for c in FLAG_COLUMNS:
        df[c] = False
    df.to_parquet(args.out, index=False, compression="zstd")
    print(f"{args.out}: {df.diaObjectId.nunique()} objects, {len(df)} rows, {nvis} visits")


if __name__ == "__main__":
    main()
