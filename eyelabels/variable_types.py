"""Light-curve shape measures and the variable-type tags and classes that follow from them.

    python eyelabels/variable_types.py measure EYE_DIR PICKS BEST_PREFIX OUT_CSV
    python eyelabels/variable_types.py retag EYE_DIR PICKS STATS_CSV [--not-unequal FILE] > changed.txt

measure, for each periodic, cuts, psf, ap and fold star with a shape class and P under 8 h:
- rise: fraction of the cycle spent brightening in a three-harmonic fit at P (sawtooth about 0.3, sinusoid 0.5);
- dchi_odd: chi-square drop from adding the odd harmonics of 2P to its even ones in the Nov 29 to 30 block, after
  4-sigma clipping and with a linear trend. Alternate cycles that differ (unequal minima or maxima) give a large
  value; a pulsator at P gives none. The 7 h Nov 17 block covers less than one cycle of 2P and is left out.

retag rewrites the delta Scuti tags in EYE_DIR/labels.csv for stars OGLE does not list as delta Scuti:
- sawtooth (rise under 0.4) with P under 6 h, or any shape with P under 2.5 h (too short for a contact binary at
  2P): "delta Scuti candidate", whatever the magnitude;
- dchi_odd over 50, unless listed in --not-unequal after inspection: "unequal halves at 2P, EW more likely";
- otherwise "delta Scuti or EW at 2P", with whether the star lies on the delta Scuti period-luminosity relation
  (within 1 mag of slope -2.89 through OGLE's LMC delta Scuti, F146 = 17.94 - 2.89 log P[d]) or below it.
It also writes EYE_DIR/types.csv, the intrinsic SCoPe classes to post beside the shape class: OGLE delta Scuti,
RR Lyrae, Cepheid and type II Cepheid matches at 0.9, uncatalogued delta Scuti, RR Lyrae and Cepheid candidates
at 0.5. Blends get none: stars labelled blend and those blends.py measure keeps as blends. The changed panels are
printed per kind for post_orcus.py --update-notes.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.timeseries import LombScargle

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/fritz")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from post_l2 import roman_name  # noqa: E402
from sheets import mags  # noqa: E402

KINDS = ["per", "cut", "psf", "ap", "fold"]
SHAPES = ["sinusoidal", "sawtooth", "EW", "EB", "EA", "periodic"]
PL_ZERO, PL_SLOPE = 17.94, -2.89
DSCT, UNEQUAL, EITHER = "delta Scuti candidate", "unequal halves at 2P, EW more likely", "delta Scuti or EW at 2P"
ON_PL, BELOW_PL = "on the delta Scuti period-luminosity relation", "below the delta Scuti period-luminosity relation"
OGLE_CLASS = {"dsct singlemode": "Delta Scu", "dsct multimode": "Delta Scu", "rrlyr RRab": "RR Lyrae ab",
              "rrlyr RRc": "RR Lyrae c", "rrlyr RRd": "RR Lyrae d", "rrlyr aRRd": "RR Lyrae d", "cep F": "F",
              "cep 1O": "O", "cep 2O": "O", "cep 1O/2O": "O", "cep 1O/2O/3O": "O", "t2cep BLHer": "BL Her",
              "t2cep WVir": "W Virginis", "t2cep RVTau": "RV Tau"}


def labelled(eye):
    L = pd.read_csv(f"{eye}/labels.csv")
    cols = ["panel", "name", "mag", "period_h"]
    return pd.concat([L[L.sheet_file == k].merge(pd.read_csv(f"{eye}/{k}.csv")[cols], on="panel") for k in KINDS])


def picks_for(names, picks):
    """Picks rows for the names; names that differ from the picks' by rounding match within 0.5 arcsec."""
    p = pd.read_csv(picks)
    p.index = [roman_name(a, b) for a, b in zip(p.ra, p.dec)]
    out = p.reindex(names)
    miss = [n for n in names if n not in p.index]
    if miss:
        c = SkyCoord([re.sub(r"Roman-J(\d\d)(\d\d)([\d.]+)([+-]\d\d)(\d\d)([\d.]+)", r"\1h\2m\3s \4d\5m\6s", n) for n in miss])
        i, sep, _ = c.match_to_catalog_sky(SkyCoord(p.ra.values, p.dec.values, unit="deg"))
        for n, j, s in zip(miss, i, sep.arcsec):
            if s < 0.5:
                out.loc[n] = p.iloc[j]
    return out


def fit(t, m, w, ks, trend=False):
    cols = [np.ones_like(t)] + ([t - t.mean()] if trend else []) + [f(k * w * t) for k in ks for f in (np.cos, np.sin)]
    A = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(A, m, rcond=None)
    return m - A @ c, c


def measure_star(bl, period_h):
    t = np.concatenate([b[0] for b in bl])
    m = np.concatenate([b[1] for b in bl])
    f0 = 24 / period_h
    fr = np.linspace(0.97 * f0, 1.03 * f0, 600)
    f = fr[np.argmax(LombScargle(t, m, nterms=2).power(fr))]
    out = dict(P_h=24 / f, dchi_odd=np.nan)
    keep = np.ones(len(t), bool)
    for _ in range(2):
        r, c = fit(t[keep], m[keep], 2 * np.pi * f, [1, 2, 3])
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        rr, _ = fit(t, m, 2 * np.pi * f, [1, 2, 3])
        keep = np.abs(rr - np.median(r)) < 4 * s
    ph = np.linspace(0, 1, 1000, endpoint=False)
    A = np.column_stack([np.ones_like(ph)] + [g(2 * np.pi * k * ph) for k in (1, 2, 3) for g in (np.cos, np.sin)])
    mod = A @ c
    out["rise"] = (ph[np.argmin(mod)] - ph[np.argmax(mod)]) % 1  # magnitudes: brightest is the minimum
    out["amp"] = float(np.ptp(mod))
    long = [b for b in bl if np.ptp(b[0]) * 24 >= 2 * 2 * period_h]
    if long:
        tb, mb = max(long, key=lambda b: len(b[0]))
        w2 = np.pi * f
        keep = np.ones(len(tb), bool)
        for _ in range(2):
            r, _ = fit(tb[keep], mb[keep], w2, [1, 2, 3, 4], trend=True)
            s = 1.4826 * np.median(np.abs(r - np.median(r)))
            rr, _ = fit(tb, mb, w2, [1, 2, 3, 4], trend=True)
            keep = np.abs(rr - np.median(r)) < 4 * s
        r_all, _ = fit(tb[keep], mb[keep], w2, [1, 2, 3, 4], trend=True)
        r_even, _ = fit(tb[keep], mb[keep], w2, [2, 4], trend=True)
        out["dchi_odd"] = (np.sum(r_even ** 2) - np.sum(r_all ** 2)) / s ** 2
    return out


def measure(args):
    d = labelled(args.eye)
    d = d[d.light_curve_class.isin(SHAPES) & (d.period_h < 8)].reset_index(drop=True)
    p = picks_for(list(d.name), args.picks)
    F, T = [], []
    for b in (0, 1):
        z = np.load(f"{args.best}_b{b}_lc.npz")
        F.append(z["F"])
        T.append(z["mjd"])
    rows = []
    for r in d.itertuples():
        pk = p.loc[r.name]
        if pk.isna().all():
            continue
        bl = []
        for b, st in ((0, pk.star0), (1, pk.star1)):
            if st >= 0:
                ok, m = mags(F[b][:, int(st)])
                bl.append((T[b][ok], m[ok]))
        rows.append(dict(sheet_file=r.sheet_file, panel=r.panel, name=r.name) | measure_star(bl, r.period_h))
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(len(rows), "stars measured")


def at_2p(chunk, P):
    """Whether a note chunk offers an EW at twice the period P (h)."""
    m = re.fullmatch(r"could be EW at (2P|([\d.]+) h)", chunk)
    return bool(m) and (m.group(2) is None or abs(float(m.group(2)) / (2 * P) - 1) < 0.05)


def candidate_classes(note):
    """Intrinsic classes an uncatalogued star's note supports."""
    out = []
    chunks = note.split("; ")
    if DSCT in chunks:
        out.append("Delta Scu")
    if any(c.startswith("RR Lyrae candidate") for c in chunks):
        out.append("RR Lyrae")
    if any(re.match(r"(possible |weak )?(short-period )?Cepheid( candidate)?\b", c) for c in chunks):
        out.append("Cepheid")
    if any(c.startswith("possible type II Cepheid") for c in chunks):
        out.append("Cepheid type-II")
    return out


def retag(args):
    L = pd.read_csv(f"{args.eye}/labels.csv")
    S = pd.read_csv(args.stats).set_index(["sheet_file", "panel"])
    sheets = []
    for k in L.sheet_file.unique():
        s = pd.read_csv(f"{args.eye}/{k}.csv")
        sheets.append(s.reindex(columns=["panel", "name", "mag", "period_h"]).assign(sheet_file=k))
    L = L.merge(pd.concat(sheets, ignore_index=True), on=["sheet_file", "panel"], how="left")
    known = picks_for(list(L.name), args.picks).known.fillna("").to_numpy()
    not_unequal = set(open(args.not_unequal).read().split()) if args.not_unequal else set()
    tags = (DSCT, "too faint for delta Scuti")
    blended = set()
    if os.path.exists(f"{args.eye}/blends.csv"):
        b = pd.read_csv(f"{args.eye}/blends.csv").query("blend_probability.notna()")
        blended = set(zip(b.sheet_file, b.panel))
    changed, types = {}, []
    for i, r in L.iterrows():
        star = r["name"]  # r.name is the row label under iterrows
        note = r.note if isinstance(r.note, str) else ""
        chunks = note.split("; ") if note else []
        k = known[i]
        blend = r.light_curve_class == "blend" or (r.sheet_file, r.panel) in blended
        if not blend:
            for o in re.findall(r"OGLE-LMC-(?:DSCT|RRLYR|CEP|T2CEP)-\d+ \(([^)]*)\)", k):
                types.append((r.sheet_file, r.panel, star, OGLE_CLASS[o], 0.9, "OGLE"))
        if any(c in tags for c in chunks) and "DSCT" not in k and (r.sheet_file, r.panel) in S.index:
            s = S.loc[(r.sheet_file, r.panel)]
            P = s.P_h

            first = next(j for j, c in enumerate(chunks) if c in tags)
            before = [c for c in chunks[:first] if not at_2p(c, P)]
            after = [c for c in chunks[first:] if c not in tags and not at_2p(c, P)]
            if (s.rise < 0.4 and P < 6) or P < 2.5:
                new = [DSCT]
            elif s.dchi_odd > 50 and star not in not_unequal:
                new = [UNEQUAL]
            else:
                res = r.mag - (PL_ZERO + PL_SLOPE * np.log10(P / 24))
                new = [EITHER, ON_PL if res < 1 else BELOW_PL]
            out = "; ".join(before + new + after)
            if out != note:
                L.loc[i, "note"] = out
                changed.setdefault(r.sheet_file, []).append(int(r.panel))
            note = out
        if not blend and not re.search(r"OGLE-LMC-", k):
            types += [(r.sheet_file, r.panel, star, c, 0.5, "candidate") for c in candidate_classes(note)]
    L.drop(columns=["name", "mag", "period_h"]).to_csv(f"{args.eye}/labels.csv", index=False)
    pd.DataFrame(types, columns=["sheet_file", "panel", "name", "classification", "probability", "basis"]).to_csv(
        f"{args.eye}/types.csv", index=False)
    for k, v in changed.items():
        print(k, " ".join(map(str, v)))
    print(sum(map(len, changed.values())), "notes changed;", len(types), "intrinsic classes", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    for a in ("eye", "picks", "best", "out"):
        m.add_argument(a)
    t = sub.add_parser("retag")
    for a in ("eye", "picks", "stats"):
        t.add_argument(a)
    t.add_argument("--not-unequal")
    args = ap.parse_args()
    (measure if args.cmd == "measure" else retag)(args)


if __name__ == "__main__":
    main()
