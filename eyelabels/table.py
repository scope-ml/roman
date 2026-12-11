"""Write every eye label with its source name and the period it implies.

    python eyelabels/table.py EYE_DIR eyelabels/m_eye_labels.csv

period_h is the period in hours the label stands for: for per and cut the posted Lomb-Scargle period, doubled when
the label's period is "alternative"; for psf, ap and fold the posted or alternative period of those sheets; empty
for dips and for "unclear". intrinsic lists the SCoPe classes of EYE_DIR/types.csv (variable_types.py retag)
posted beside the shape class, each with its probability. blend is the probability of the blend class posted beside
the shape class of stars blends.py measure keeps as blends, and psf_to_aperture its PSF to aperture amplitude ratio.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("eye")
    ap.add_argument("out")
    args = ap.parse_args()
    L = pd.read_csv(f"{args.eye}/labels.csv")
    parts = []
    for kind, d in L.groupby("sheet_file", sort=False):
        meta = pd.read_csv(f"{args.eye}/{kind}.csv")
        d = d.merge(meta, on="panel", how="left", suffixes=("", "_sheet"))
        if kind in ("per", "cut"):
            used = d.period_h * np.where(d.period == "alternative", 2, 1)
        elif kind == "dip":
            used = np.nan
        else:
            used = np.select([d.period == "posted", d.period == "alternative"], [d.period_h, d.alt_h], np.nan)
        d["period_used_h"] = np.round(used, 3)
        parts.append(d[["name", "sheet_file", "sheet", "panel", "mag", "flux", "light_curve_class", "confidence", "period",
                        "period_used_h", "note"]])
    out = pd.concat(parts, ignore_index=True)
    T = pd.read_csv(f"{args.eye}/types.csv")
    T["c"] = T.classification + " " + T.probability.map("{:.1f}".format)
    out["intrinsic"] = out.set_index(["sheet_file", "panel"]).index.map(T.groupby(["sheet_file", "panel"]).c.agg("; ".join))
    B = pd.read_csv(f"{args.eye}/blends.csv").set_index(["sheet_file", "panel"])
    key = out.set_index(["sheet_file", "panel"]).index
    out["blend"] = key.map(B.blend_probability)
    out["psf_to_aperture"] = key.map(B.psf_ratio)
    out = out.rename(columns={"sheet_file": "sheets", "period_used_h": "period_h"})
    out.to_csv(args.out, index=False)
    print(len(out), "labels,", out.name.nunique(), "stars")
    print(out.groupby("sheets").size().to_string())


if __name__ == "__main__":
    main()
