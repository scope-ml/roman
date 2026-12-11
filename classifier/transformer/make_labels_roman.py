"""Roman fine-tuning labels from our catalogue truth set, in the table format of src_roman_ft
(oid, label, field, period; plus key, source catalogue and class). Labels use the DP2 taxonomy (taxonomy_default.json):
leaves EW EA EB RRab RRc DSCT RSCVn nonvar AGN YSO, parents Eclipsing and RR, held-out Cepheid.

Catalogue class -> label (anything else, e.g. LPV, SR, rotation, short timescale, ELL, VAR, is not used):
  OGLE-IV  rrlyr RRab -> RRab, rrlyr RRc -> RRc, rrlyr RRd -> RR, dsct * -> DSCT, ecl NC / ecl C -> Eclipsing,
           cep * / t2cep * -> Cepheid
  VSX      RRAB -> RRab, RRC -> RRc, EW -> EW, EA -> EA, E -> Eclipsing, DSCT / DSCTC / SXPHE / DSCT+GDOR /
           DSCT|GDOR|SXPHE -> DSCT, RS -> RSCVn, DCEP / DCEPS / DCEPS: / CWA / CWB -> Cepheid
  ZTF      EW -> EW, RR -> RR, RRc -> RRc, DSCT -> DSCT, RSCVN -> RSCVn, CEPII -> Cepheid
  Gaia DR4 rrlyrae -> RR, eclipsing_binary -> Eclipsing, cepheid -> Cepheid;   Gaia DR3 RR -> RR, ECL -> Eclipsing
One label per object: the highest-priority catalogue (OGLE-IV, VSX, ZTF, Gaia DR4, Gaia DR3) decides; a parent label
(RR, Eclipsing) is replaced by the highest-priority leaf of the same family from another catalogue. The period comes from
the row that gave the label. field = dataset (M 0, Q 1, M13 2, Kepler 3).
Orcus labels can be appended later in the same format. Usage: python make_labels_roman.py TRUTH_CSV IDS_PARQUET OUT_CSV"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TRUTH, IDS, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
assert not OUT.exists(), OUT
PRIORITY = ["OGLE-IV", "VSX", "ZTF Chen2020", "Gaia DR4", "Gaia DR3"]
FIELD = {"M": 0, "Q": 1, "M13": 2, "Kepler": 3}
FAMILY = {"RRab": "RR", "RRc": "RR", "RR": "RR", "EW": "Eclipsing", "EA": "Eclipsing", "EB": "Eclipsing",
          "Eclipsing": "Eclipsing"}


def label(catalog, cls):
    c = str(cls)
    if catalog == "OGLE-IV":
        if c == "rrlyr RRab": return "RRab"
        if c == "rrlyr RRc": return "RRc"
        if c == "rrlyr RRd": return "RR"
        if c.startswith("dsct"): return "DSCT"
        if c in ("ecl NC", "ecl C"): return "Eclipsing"
        if c.startswith("cep") or c.startswith("t2cep"): return "Cepheid"
    elif catalog == "VSX":
        return {"RRAB": "RRab", "RRC": "RRc", "EW": "EW", "EA": "EA", "E": "Eclipsing", "DSCT": "DSCT", "DSCTC": "DSCT",
                "SXPHE": "DSCT", "DSCT+GDOR": "DSCT", "DSCT|GDOR|SXPHE": "DSCT", "RS": "RSCVn", "DCEP": "Cepheid",
                "DCEPS": "Cepheid", "DCEPS:": "Cepheid", "CWA": "Cepheid", "CWB": "Cepheid"}.get(c)
    elif catalog == "ZTF Chen2020":
        return {"EW": "EW", "RR": "RR", "RRc": "RRc", "DSCT": "DSCT", "RSCVN": "RSCVn", "CEPII": "Cepheid"}.get(c)
    elif catalog.startswith("Gaia DR4"):
        return {"rrlyrae": "RR", "eclipsing_binary": "Eclipsing", "cepheid": "Cepheid"}.get(c)
    elif catalog == "Gaia DR3":
        return {"RR": "RR", "ECL": "Eclipsing"}.get(c)
    return None


t = pd.read_csv(TRUTH)
t["label"] = [label(a, b) for a, b in zip(t.catalog, t.cat_class)]
t = t[t.label.notna() & t.roman_object.notna()].copy()
t["prio"] = [next(i for i, p in enumerate(PRIORITY) if c.startswith(p)) for c in t.catalog]
t["key"] = t.dataset + ":" + t.roman_skycell + ":" + t.roman_object.astype(np.int64).astype(str)
rows = []
for key, g in t.sort_values("prio", kind="stable").groupby("key", sort=False):
    best = g.iloc[0]
    if best.label in ("RR", "Eclipsing"):
        leaf = g[(g.label != best.label) & (g.label.map(FAMILY) == best.label)]
        if len(leaf):
            best = leaf.iloc[0]
    rows.append(dict(key=key, label=best.label, field=FIELD[best.dataset], period=best.period, catalog=best.catalog,
                     cat_class=best.cat_class, n_catalogues=g.catalog.nunique()))
lab = pd.DataFrame(rows)
ids = pd.read_parquet(IDS, columns=["rid", "key"])
lab = lab.merge(ids, on="key", how="left")
print(f"labelled objects {len(lab)}; not in the cache {int(lab.rid.isna().sum())} (dropped)")
lab = lab[lab.rid.notna()].copy()
lab.insert(0, "oid", lab.pop("rid").astype(np.int64))
lab.to_csv(OUT, index=False)
print(lab.label.value_counts().to_string())
print("wrote", OUT, len(lab))
