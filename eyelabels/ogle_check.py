"""Compare eye labels with the OGLE types and periods of matched stars.

    python eyelabels/ogle_check.py dip|per|cut EYE_DIR PICKS

Prints the classes per OGLE type, the ratio of the label's period (twice the posted one for "alternative") to the
catalogue period, and how many stars of each OGLE type carry the matching note tag.
"""
import argparse
import re
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/fritz")
from post_l2 import roman_name  # noqa: E402

TAGS = {"RRLYR": "RR Lyrae candidate", "DSCT": "delta Scuti candidate", "CEP": "Cepheid", "ECL": "EW at"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["dip", "per", "cut"])
    ap.add_argument("eye")
    ap.add_argument("picks")
    args = ap.parse_args()
    meta = pd.read_csv(f"{args.eye}/{args.kind}.csv").set_index("panel")
    L = pd.read_csv(f"{args.eye}/labels.csv")
    d = L[L.sheet_file == args.kind].set_index("panel")
    p = pd.read_csv(args.picks)
    known = pd.Series(p.known.fillna("").to_numpy(), index=[roman_name(a, b) for a, b in zip(p.ra, p.dec)])
    k = known.reindex(meta.name.reindex(d.index)).fillna("").to_numpy()
    d["ogle"] = [m.group(1) if (m := re.search(r"OGLE-LMC-([A-Z0-9]+)-", s)) else "" for s in k]
    d["ogle_p"] = [float(m.group(1)) if (m := re.search(r"catalogue period ([0-9.]+) d", s)) else float("nan") for s in k]
    if "period_h" in meta:
        d["P_h"] = meta.period_h.reindex(d.index) * d.period.map({"posted": 1, "alternative": 2})
    o = d[d.ogle != ""]
    print(len(d), "labelled;", len(o), "with an OGLE match")
    print(pd.crosstab(o.ogle, o.light_curve_class, margins=True).to_string())
    if "P_h" in o:
        o = o.assign(r=o.P_h / (24 * o.ogle_p))
        bins = pd.cut(o.r, [0, 0.45, 0.55, 0.95, 1.05, 1.9, 2.1, 99])
        print("label period / OGLE period, for stars with a catalogue period:")
        print(pd.crosstab(o.ogle, bins).to_string())
    for t, tag in TAGS.items():
        s = o[o.ogle == t]
        print(f"OGLE {t}: {len(s)}, noted '{tag}': {s.note.str.contains(tag).sum()}")


if __name__ == "__main__":
    main()
