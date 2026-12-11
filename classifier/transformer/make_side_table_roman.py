"""Side table for Roman fine-tuning: oid (= rid), gal_b (deg, from each object's median RA/Dec in the
cache's ids.parquet), parallax and parallax_error (mas, Gaia). Gaia is optional: give a parquet with columns key, parallax,
parallax_error (already cross-matched to the Roman keys); without it parallax stays NaN. Both inputs are switched off in
fine-tuning by default (--use-parallax, --use-latitude). Usage: python make_side_table_roman.py IDS_PARQUET OUT [GAIA_PARQUET]"""
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

IDS, OUT = sys.argv[1], Path(sys.argv[2])
assert not OUT.exists(), OUT
ids = pd.read_parquet(IDS, columns=["rid", "key", "ra", "dec"])
gal = SkyCoord(ra=ids.ra.to_numpy() * u.deg, dec=ids.dec.to_numpy() * u.deg).galactic
out = pd.DataFrame({"oid": ids.rid.astype(np.int64), "key": ids.key, "gal_b": gal.b.deg,
                    "parallax": np.nan, "parallax_error": np.nan})
if len(sys.argv) > 3:
    g = pd.read_parquet(sys.argv[3], columns=["key", "parallax", "parallax_error"]).drop_duplicates("key")
    out = out.drop(columns=["parallax", "parallax_error"]).merge(g, on="key", how="left")
out.to_parquet(OUT, index=False)
print("wrote", OUT, len(out), "| with parallax", int(np.isfinite(out.parallax).sum()))
