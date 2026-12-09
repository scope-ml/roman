"""Known variables around a field centre, as one table for l2_merge.py --known.

    python crossmatch/l2_known.py known_m.csv 80.1835 -69.5507 --radius 0.5 --ogle ogle --gaia
    python crossmatch/l2_known.py known_m13.csv 250.4229 36.4613 --radius 0.4 --ztf --gaia

Catalogs as in known_variables.py, with match radii for L2 positions, which carry no correction
for the offset from OGLE: OGLE-IV LMC variables within 0.6" (--ogle, a folder of ident and
period files), Gaia DR3 variability classes from VizieR (I/358/vclassre) within 0.4", and ZTF
periodic variables within 1".
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from known_variables import read_ogle, vizier, ztf  # noqa: E402


def gaia_classes(ra, dec, radius):
    t = vizier("I/358/vclassre", ra, dec, radius)
    if t.empty:
        return t
    return pd.DataFrame(dict(catalog="gaia", id="Gaia DR3 " + t.Source.astype(str), cat_ra=t._RAJ2000,
                             cat_dec=t._DEJ2000, cat_class=t.Class.astype(str), cat_period=np.nan,
                             cat_mag=np.nan, cat_amp=np.nan, radius=0.4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("ra", type=float)
    ap.add_argument("dec", type=float)
    ap.add_argument("--radius", type=float, default=0.5, help="deg")
    ap.add_argument("--ogle", type=pathlib.Path, help="folder of OGLE-IV LMC ident and period files")
    ap.add_argument("--gaia", action="store_true")
    ap.add_argument("--ztf", action="store_true")
    a = ap.parse_args()
    parts = []
    if a.ogle:
        og = read_ogle(a.ogle)
        cosd = np.cos(np.radians(a.dec))
        near = np.hypot((og.cat_ra - a.ra) * cosd, og.cat_dec - a.dec) < a.radius
        parts.append(og[near].assign(radius=0.6))
    if a.gaia:
        parts.append(gaia_classes(a.ra, a.dec, a.radius))
    if a.ztf:
        parts.append(ztf(a.ra, a.dec, a.radius))
    t = pd.concat([p for p in parts if len(p)], ignore_index=True)
    t.to_csv(a.out, index=False)
    print(len(t), "known variables:", t.catalog.value_counts().to_dict())


if __name__ == "__main__":
    main()
