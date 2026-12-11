"""Join label rows for one sheet set, check them and write them into labels.csv.

    python eyelabels/merge.py dip|per|cut EYE_DIR PART [PART ...]

Each PART holds rows "<kind>,<panel>,<class>,<confidence>,<period>,<note>" without a header, as the labellers
write them. Together they must give every panel of EYE_DIR/{kind}.csv once, a class of taxonomy 3, a confidence
of high, medium or low, and a period of none for dips or posted or alternative otherwise. The kind's rows in
EYE_DIR/labels.csv are replaced.
"""
import argparse

import pandas as pd

COLS = ["sheet_file", "panel", "light_curve_class", "confidence", "period", "note"]
CLASSES = {"EA", "EB", "EW", "blend", "ccd artifact", "dipping", "long timescale", "periodic", "sinusoidal", "sawtooth"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["dip", "per", "cut"])
    ap.add_argument("eye")
    ap.add_argument("parts", nargs="+")
    args = ap.parse_args()
    n = len(pd.read_csv(f"{args.eye}/{args.kind}.csv"))
    d = pd.concat([pd.read_csv(f, header=None, names=COLS) for f in args.parts]).sort_values("panel", ignore_index=True)
    assert (d.sheet_file == args.kind).all(), d[d.sheet_file != args.kind]
    assert list(d.panel) == list(range(n)), sorted(set(range(n)) ^ set(d.panel))[:20] or d.panel[d.panel.duplicated()].tolist()[:20]
    assert d.light_curve_class.isin(CLASSES).all(), d[~d.light_curve_class.isin(CLASSES)]
    assert d.confidence.isin(["high", "medium", "low"]).all(), d[~d.confidence.isin(["high", "medium", "low"])]
    periods = ["none"] if args.kind == "dip" else ["posted", "alternative"]
    assert d.period.isin(periods).all(), d[~d.period.isin(periods)]
    L = pd.read_csv(f"{args.eye}/labels.csv")
    L = pd.concat([L[L.sheet_file != args.kind], d], ignore_index=True)
    L.to_csv(f"{args.eye}/labels.csv", index=False)
    print(len(d), args.kind, "labels;", len(L), "rows in labels.csv")
    print(pd.crosstab(d.light_curve_class, d.confidence, margins=True).to_string())


if __name__ == "__main__":
    main()
