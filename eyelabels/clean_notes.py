"""Hold eye-label notes to what the sheets and the catalogues support, and print the panels whose note changed.

    python eyelabels/clean_notes.py dip|per|cut EYE_DIR PICKS > changed.txt

- Each block of a sheet is normalised to its own median, so a note comparing the Nov 17 level with Nov 29 to 30
  becomes "Nov 17 level not comparable"; notes blaming the offset on calibration or instruments go.
- Notes naming another panel go: stars with the same period are arcminutes apart and share it through the
  Lomb-Scargle frequency grid.
- "RR Lyrae candidate" outside F146 18.8 to 20.6 (OGLE's RR Lyrae: 19.3 to 20.05) becomes "outside the RR Lyrae
  magnitude range", unless OGLE lists the star as an RR Lyrae: at one distance they share a magnitude.
delta Scuti tags are set from the light curve's shape and period by variable_types.py retag, run after this. The
kind's rows in EYE_DIR/labels.csv are rewritten; post_orcus.py --update-notes takes the printed panels.
"""
import argparse
import re
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/fritz")
from post_l2 import roman_name  # noqa: E402

LEVEL = "Nov 17 level not comparable (each block is normalised to its own median)"
OTHER_PANEL = r"#\d+|panels? \d+|\b(as|with|and|of|like) \d{3,4}\b|\d{3,4}/\d{3,4}"


def clean(note, mag, known):
    out = []
    for c in note.split("; "):
        if re.search(r"Nov 17", c) and re.search(r"brighter|fainter|offset|Blazhko", c) and not re.search(r"in phase|out of phase|track", c):
            c = LEVEL
        elif re.fullmatch(r"(offset could be instrumental|possible flare or offset|\(?block offset\?\)?)", c):
            continue
        if re.search(OTHER_PANEL, c):
            continue
        if c.startswith("RR Lyrae candidate") and not 18.8 <= mag <= 20.6 and "RRLYR" not in known:
            c = "outside the RR Lyrae magnitude range"
        if c not in out:
            out.append(c)
    return "; ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["dip", "per", "cut"])
    ap.add_argument("eye")
    ap.add_argument("picks")
    args = ap.parse_args()
    meta = pd.read_csv(f"{args.eye}/{args.kind}.csv").set_index("panel")
    p = pd.read_csv(args.picks)
    known = pd.Series(p.known.fillna("").to_numpy(), index=[roman_name(a, b) for a, b in zip(p.ra, p.dec)])
    known = known.reindex(meta.name).fillna("").set_axis(meta.index)
    L = pd.read_csv(f"{args.eye}/labels.csv")
    rows = L.sheet_file == args.kind
    new = [clean(r.note, meta.mag[r.panel], known[r.panel]) for r in L[rows].itertuples()]
    changed = L[rows].panel[L[rows].note != new].tolist()
    L.loc[rows, "note"] = new
    L.to_csv(f"{args.eye}/labels.csv", index=False)
    print(len(changed), "notes changed", file=sys.stderr)
    print(" ".join(map(str, changed)))


if __name__ == "__main__":
    main()
