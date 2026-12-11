"""Stars for the baseline classifier: the eye-labelled picks and a sample of non-variable stars.

    python classifier/training_set.py LABELS PICKS STATS_PREFIX CANDIDATES OUT_CSV [--n-nonvar 6000] [--seed 1]

LABELS is eyelabels/m_eye_labels.csv, PICKS the picks table (star0, star1, known), STATS_PREFIX_b{0,1}_stats.parquet
the per-block star statistics of l2_lc.py, whose rows the picks' star0 and star1 index, and CANDIDATES the merged
candidate table of l2_merge.py. Each labelled star keeps its eye class as label and its blends.py blend probability
as blend, since a blend shows its source's shape in the aperture flux. Non-variable stars are drawn from the stars
more than 1 arcsec from every candidate, matched to the labelled stars in F146 (0.25 mag bins) and in whether Nov 29
to 30 covers them, so neither tells the classes apart. A star in block 0 is matched to block 1 within 0.3 arcsec.

OUT_CSV has name, ra, dec, star0, star1, mag, label, confidence, blend and ogle, the OGLE-IV type and subtype of a catalogue match
("ECL NC", "RRLYR RRab", "DSCT singlemode", "CEP 1O", ...), which the eye labels did not use and so checks predictions
independently.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/eyelabels")
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/fritz")
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/lightcurves")
from export_l2_scope import block_stars, chord, xyz  # noqa: E402
from post_l2 import roman_name  # noqa: E402
from variable_types import picks_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels")
    ap.add_argument("picks")
    ap.add_argument("stats")
    ap.add_argument("candidates")
    ap.add_argument("out")
    ap.add_argument("--n-nonvar", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    T = pd.read_csv(args.labels)
    p = picks_for(list(T.name), args.picks)
    T = T.assign(ra=p.ra.values, dec=p.dec.values, star0=p.star0.values, star1=p.star1.values, known=p.known.values)
    missing = T.star0.isna()
    print(f"{missing.sum()} labelled stars are no longer picks and are left out", file=sys.stderr)
    T = T[~missing]
    T["label"] = T.light_curve_class
    m = T.known.fillna("").str.extract(r"OGLE-LMC-([A-Z0-9]+)-\d+ \(\w+ ([^)]*)\)")
    T["ogle"] = (m[0] + " " + m[1]).where(m[0].notna())
    lab = T[["name", "ra", "dec", "star0", "star1", "mag", "label", "confidence", "blend", "ogle"]].copy()

    pool = block_stars(args.stats)

    C = pd.read_csv(args.candidates, usecols=["ra", "dec"])
    near = cKDTree(xyz(C.ra, C.dec)).query(xyz(pool.ra, pool.dec), distance_upper_bound=chord(1.0))[0]
    pool = pool[~np.isfinite(near)]

    rng = np.random.default_rng(args.seed)
    bins = np.arange(16, 25.01, 0.25)
    key = lambda df: pd.cut(df.mag, bins).astype(str) + (df.star1 >= 0).map({True: "+b1", False: "b0"})  # noqa: E731
    want = key(lab).value_counts(normalize=True) * args.n_nonvar
    pk = key(pool)
    take = []
    for k, n in want.items():
        idx = np.nonzero((pk == k).values)[0]
        take.extend(rng.choice(idx, size=min(len(idx), int(round(n))), replace=False))
    nv = pool.iloc[np.sort(take)].copy()
    nv["name"] = [roman_name(a, b) for a, b in zip(nv.ra, nv.dec)]
    nv["label"], nv["confidence"], nv["blend"], nv["ogle"] = "non-variable", np.nan, np.nan, np.nan
    out = pd.concat([lab, nv[lab.columns]], ignore_index=True)
    out[["star0", "star1"]] = out[["star0", "star1"]].astype(int)
    out.to_csv(args.out, index=False)
    print(out.groupby(["label", out.ogle.notna().map({True: "OGLE", False: "no OGLE"})]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
