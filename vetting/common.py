"""Helpers shared by the vetting scripts: candidate lists, SCOPE light curves and the field's first visit."""
import pathlib

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

BANDS = ["f062", "f087", "f106", "f129", "f146", "f158", "f184", "f213"]
DIP = 0.25  # mag below the star's median in a filter that counts as a dip


def candidates(path):
    """Candidates with skycell, object and name (skycell_object when the file has no name)."""
    c = pd.read_csv(path, dtype={"skycell": str})
    if "name" not in c:
        c["name"] = c.skycell + "_" + c.object.astype(str)
    return c


def light_curves(scope_dir, prefix, skycell, program, ids=None, columns=None):
    """One program's rows of a skycell's SCOPE table, with mag and dm, the offset from the object's median in each filter."""
    filters = [("diaObjectId", "in", [int(i) for i in ids])] if ids is not None else None
    t = pd.read_parquet(pathlib.Path(scope_dir) / f"{prefix}_{skycell}.parquet", columns=columns, filters=filters)
    t = t[(t.program == program) & (t.psfFlux > 0)].copy()
    t["mag"] = 31.4 - 2.5 * np.log10(t.psfFlux)
    t["dm"] = t.mag - t.groupby(["diaObjectId", "band"]).mag.transform("median")
    return t


def first_visit(scope_dir, prefix, program):
    """MJD of the program's first exposure over every skycell of the field."""
    return min(pc.min(pq.read_table(f, columns=["expMidptMJD"], filters=[("program", "==", program)])["expMidptMJD"]).as_py()
               for f in sorted(pathlib.Path(scope_dir).glob(f"{prefix}_*.parquet")))


def separation(ra, dec, ra0, dec0):
    """Separation in arcsec, flat-sky."""
    return np.hypot((ra - ra0) * np.cos(np.radians(dec0)), dec - dec0) * 3600
