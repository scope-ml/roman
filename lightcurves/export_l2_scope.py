"""Write L2 light curves as a SCOPE DP2-style forced-photometry Parquet.

    python lightcurves/export_l2_scope.py LC_PREFIX OUT_PARQUET --stars STARS_CSV
    python lightcurves/export_l2_scope.py LC_PREFIX OUT_PARQUET --all-stars STATS_PREFIX [--stars-per-file 10000]

LC_PREFIX_b0_lc.npz and LC_PREFIX_b1_lc.npz hold the light curves of the two blocks (l2_concat.py or l2_psf.py
output, fluxes in nJy), whose columns are the rows of STATS_PREFIX_b{0,1}_stats.parquet. --stars exports the stars
of a CSV with ra, dec, star0 and star1, the star's column in each block or -1 where a block lacks it. --all-stars
exports every star, matching block 0 to block 1 within 0.3 arcsec, and writes the star table (diaObjectId, name, ra,
dec, mag, star0, star1) to OUT_stars.csv beside OUT_PARQUET. generate-features-rubin reads a whole file into memory,
so --stars-per-file N writes OUT_part000.parquet, OUT_part001.parquet, ... of N stars each in place of OUT_PARQUET,
and the star table gets a part column.

diaObjectId is the row in the star table, visit is block * 100000 + exposure, detector is the WFI detector of the
point, and the flag columns are false, since l2_lc.py keeps only clean detections. SCOPE reads the file with
`generate-features-rubin --release roman`.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

FLAG_COLUMNS = ["psfFlux_flag", "pixelFlags_bad", "pixelFlags_cr", "pixelFlags_edge", "pixelFlags_saturated",
                "pixelFlags_suspect", "invalidPsfFlag"]
CHUNK = 20000  # stars per row group


def xyz(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def chord(arcsec):
    return 2 * np.sin(np.radians(arcsec / 3600) / 2)


def block_stars(stats):
    """Every star of the two blocks: block 1 stars with their block 0 match, then block 0 stars without one."""
    st0 = pd.read_parquet(f"{stats}_b0_stats.parquet", columns=["ra", "dec", "mag"])
    st1 = pd.read_parquet(f"{stats}_b1_stats.parquet", columns=["ra", "dec", "mag"])
    d, j = cKDTree(xyz(st0.ra, st0.dec)).query(xyz(st1.ra, st1.dec), distance_upper_bound=chord(0.3))
    hit = np.isfinite(d)
    only0 = np.setdiff1d(np.arange(len(st0)), j[hit])
    return pd.concat([
        pd.DataFrame(dict(ra=st1.ra, dec=st1.dec, mag=st1.mag, star0=np.where(hit, j, -1), star1=np.arange(len(st1)))),
        pd.DataFrame(dict(ra=st0.ra.values[only0], dec=st0.dec.values[only0], mag=st0.mag.values[only0], star0=only0,
                          star1=-1)),
    ], ignore_index=True)


def roman_names(ra, dec):
    s = SkyCoord(ra, dec, unit="deg").to_string("hmsdms", sep="", precision=2, pad=True)
    return ["Roman-J" + x.replace(" ", "")[:-1] for x in s]


def chunk_table(S, rows, blocks, band):
    parts = []
    for b, z in enumerate(blocks):
        r = rows[S[f"star{b}"].values[rows] >= 0]
        cols = S[f"star{b}"].values[r]
        F, E, D = z["F"][:, cols], z["E"][:, cols], z["D"][:, cols]
        iexp = np.repeat(np.arange(F.shape[0]), len(r))
        irow = np.tile(r, F.shape[0])
        f, e, d = F.ravel(), E.ravel(), D.ravel()
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
        parts.append(pd.DataFrame({
            "diaObjectId": irow[ok].astype(np.int64),
            "visit": (b * 100000 + iexp[ok]).astype(np.int64),
            "detector": d[ok].astype(np.int64),
            "band": band,
            "expMidptMJD": z["mjd"][iexp[ok]],
            "psfFlux": f[ok].astype(np.float64),
            "psfFluxErr": e[ok].astype(np.float64),
            "ra": S.ra.values[irow[ok]],
            "dec": S.dec.values[irow[ok]],
        }))
    df = pd.concat(parts, ignore_index=True)
    df = df.iloc[np.lexsort((df.expMidptMJD.values, df.diaObjectId.values))]
    for c in FLAG_COLUMNS:
        df[c] = False
    return pa.Table.from_pandas(df, preserve_index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lc")
    ap.add_argument("out", type=pathlib.Path)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--stars")
    which.add_argument("--all-stars", metavar="STATS_PREFIX")
    ap.add_argument("--band", default="f146")
    ap.add_argument("--stars-per-file", type=int)
    args = ap.parse_args()

    if args.stars:
        S = pd.read_csv(args.stars)
    else:
        S = block_stars(args.all_stars)
        S.insert(0, "name", roman_names(S.ra.values, S.dec.values))
        S.insert(0, "diaObjectId", np.arange(len(S)))
        if args.stars_per_file:
            S["part"] = S.diaObjectId // args.stars_per_file
        S.to_csv(args.out.with_name(args.out.stem + "_stars.csv"), index=False)
    blocks = [np.load(f"{args.lc}_b{b}_lc.npz") for b in (0, 1)]
    blocks = [{k: z[k] for k in ("F", "E", "D", "mjd")} for z in blocks]

    per_file = args.stars_per_file or len(S)
    nrow, nfile = 0, 0
    for k, first in enumerate(range(0, len(S), per_file)):
        last = min(first + per_file, len(S))
        path = args.out.with_name(f"{args.out.stem}_part{k:03d}.parquet") if args.stars_per_file else args.out
        writer = None
        for start in range(first, last, CHUNK):
            t = chunk_table(S, np.arange(start, min(start + CHUNK, last)), blocks, args.band)
            if writer is None:
                writer = pq.ParquetWriter(path, t.schema, compression="zstd")
            writer.write_table(t)
            nrow += t.num_rows
        writer.close()
        nfile += 1
    print(f"{args.out}: {len(S)} objects, {nrow} rows in {nfile} file(s)")


if __name__ == "__main__":
    main()
