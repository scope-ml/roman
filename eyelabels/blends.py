"""Leak test for eye-labelled blends, and the shape labels that go beside their blend class.

    python eyelabels/blends.py measure EYE_DIR PICKS STATS_PREFIX LC_PREFIX
    python eyelabels/blends.py merge EYE_DIR SHAPES_DIR > changed.txt

measure takes the dip, periodic and cuts stars labelled blend because their PSF light curve varies less than the
aperture one, and the stars already in EYE_DIR/blends.csv. It fits the target's aperture variation (six harmonics at
the sheet period, or a five-point running median for dips) and fits that shape to the aperture and PSF light curves
of the target and of every catalogued star within 30 arcsec: STATS_PREFIX_b{0,1}_stats.parquet hold each block's
catalogued stars and LC_PREFIX_b{0,1}_lc.npz their aperture (F) and PSF (P) fluxes (lightcurves/l2_lc.py), in the
order the picks' star0 and star1 index. EYE_DIR/blends.csv gets, per target:
- psf_ratio and e_psf_ratio: PSF over aperture fractional amplitude. A star that varies itself sits at the centre of
  its PSF and gives about 1 (median 1.03 for 150 OGLE variables in the cuts sheets); light from an unresolved or
  misassigned neighbour enters the aperture more than the PSF fit and gives less;
- source, source_sep, source_mag: the catalogued star with the most variable flux, when it carries more than the
  target and the target's shape explains over half its variance;
- n_echo: stars within 30 arcsec where the shape explains over 30% of the variance;
- blend_probability: 0.9 when psf_ratio is below 0.5 at 3 sigma, 0.7 below 0.8, 0.5 when below 0.8 but within
  3 sigma of it or when the PSF is too noisy to tell (error 0.15 or more); empty (not a blend) when psf_ratio is 0.8
  or more with error under 0.15, or when ten or more stars echo the variation, a systematic shared across the field.

merge reads the shape labels drawn on the blend sheets (SHAPES_DIR/labels_*.txt, rows "var|dip,panel,class,
confidence,period,note", with SHAPES_DIR/var_*.csv and dip.csv mapping panels to names), puts each in place of the
blend label in EYE_DIR/labels.csv and adds the leak test to the note; a systematic becomes a ccd artifact. The
changed panels are printed per kind for post_orcus.py --relabel.
"""
import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/fritz")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from post_l2 import roman_name  # noqa: E402
from variable_types import picks_for  # noqa: E402

KINDS = ["dip", "per", "cut"]
RADIUS = 30
SYSTEMATIC = 10
PSF_WEAKER = r"PSF flux flat|PSF flat|aperture only|in aperture flux|PSF.*(?:flat|weaker|shallower|smaller|half)"


def template(t, f, period_d):
    """The target's variation at every exposure, scaled to unit peak-to-peak."""
    ok = np.isfinite(f) & (f > 0)
    if period_d:
        w = 2 * np.pi / period_d

        def design(tt):
            return np.column_stack([np.ones_like(tt)] + [g(k * w * tt) for k in range(1, 7) for g in (np.cos, np.sin)])
        c, *_ = np.linalg.lstsq(design(t[ok]), f[ok], rcond=None)
        m = design(t) @ c
    else:
        m = pd.Series(np.where(ok, f, np.nan)).rolling(5, center=True, min_periods=3).median().to_numpy()
    m = m - np.nanmedian(m)
    return m / (np.nanmax(m) - np.nanmin(m))


def project(f, tm):
    """Variable flux along the template, its error, the share of the variance it explains and the median flux."""
    ok = np.isfinite(f) & (f > 0) & np.isfinite(tm)
    if ok.sum() < 30:
        return np.nan, np.nan, np.nan, np.nan
    X = np.column_stack([np.ones(ok.sum()), tm[ok]])
    c, *_ = np.linalg.lstsq(X, f[ok], rcond=None)
    r = f[ok] - X @ c
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    v = np.sum((f[ok] - np.median(f[ok])) ** 2)
    return c[1], s / np.sqrt(np.sum((tm[ok] - tm[ok].mean()) ** 2)), 1 - np.sum(r ** 2) / v, np.median(f[ok])


def probability(ratio, err, n_echo):
    if n_echo >= SYSTEMATIC:
        return np.nan
    if not np.isfinite(ratio) or err >= 0.15:
        return 0.5
    if ratio >= 0.8:
        return np.nan
    return 0.9 if ratio + 3 * err < 0.5 else 0.7 if ratio + 3 * err < 0.8 else 0.5


def measure(args):
    L = pd.read_csv(f"{args.eye}/labels.csv")
    L = pd.concat([L[L.sheet_file == k].merge(pd.read_csv(f"{args.eye}/{k}.csv").reindex(columns=["panel", "name", "period_h"]), on="panel",
                                             how="left") for k in KINDS])
    out_csv = f"{args.eye}/blends.csv"
    done = pd.read_csv(out_csv).set_index(["sheet_file", "panel"]).index if os.path.exists(out_csv) else []
    B = L[((L.light_curve_class == "blend") & L.note.fillna("").str.contains(PSF_WEAKER, case=False))
          | L.set_index(["sheet_file", "panel"]).index.isin(done)]
    picks = picks_for(list(B.name), args.picks)
    st = [pd.read_parquet(f"{args.stats}_b{b}_stats.parquet", columns=["ra", "dec", "mag"]) for b in (0, 1)]
    Z = [np.load(f"{args.lc}_b{b}_lc.npz") for b in (0, 1)]
    rows = []
    for r in B.itertuples():
        pk = picks.loc[r.name]
        b = 1 if pk.star1 >= 0 else 0
        j = int(pk.star1 if b else pk.star0)
        s, t, FA, FP = st[b], Z[b]["mjd"], Z[b]["F"], Z[b]["P"]
        dec0 = np.radians(s.dec.values[j])
        d = np.hypot((s.ra.values - s.ra.values[j]) * np.cos(dec0), s.dec.values - s.dec.values[j]) * 3600
        tm = template(t, FA[:, j], None if r.sheet_file == "dip" else r.period_h / 24)
        near = []
        for k in np.where(d < RADIUS)[0]:
            a, p = project(FA[:, k], tm), project(FP[:, k], tm)
            near.append(dict(k=k, sep=d[k], dF_ap=a[0], e_ap=a[1], r2_ap=a[2], med_ap=a[3], dF_psf=p[0], e_psf=p[1], med_psf=p[3]))
        N = pd.DataFrame(near).set_index("k")
        me, o = N.loc[j], N.drop(j)
        ratio = (me.dF_psf / me.med_psf) / (me.dF_ap / me.med_ap)
        err = abs(ratio) * np.hypot(me.e_psf / abs(me.dF_psf), me.e_ap / abs(me.dF_ap))
        src = o[(o.r2_ap > 0.5) & (o.dF_ap > me.dF_ap)]
        n_echo = int((o.r2_ap > 0.3).sum())
        row = dict(sheet_file=r.sheet_file, panel=r.panel, name=r.name, psf_ratio=round(ratio, 3), e_psf_ratio=round(err, 3),
                   n_echo=n_echo, source="", source_sep=np.nan, source_mag=np.nan, blend_probability=probability(ratio, err, n_echo))
        if len(src):
            k = src.dF_ap.idxmax()
            row.update(source=roman_name(s.ra.values[k], s.dec.values[k]), source_sep=round(src.sep[k], 1),
                       source_mag=round(s.mag.values[k], 2))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    print(len(out), "stars;", out.blend_probability.value_counts(dropna=False).to_dict())


def leak_note(b):
    if b.n_echo >= SYSTEMATIC:
        return [f"the same variation shows in {b.n_echo} stars within {RADIUS} arcsec; a systematic"]
    if np.isnan(b.blend_probability):
        out = [f"PSF amplitude {b.psf_ratio:.2f} times the aperture amplitude; not a blend"]
    elif b.e_psf_ratio >= 0.15:
        out = [f"blend possible: PSF amplitude {b.psf_ratio:.2f} +/- {b.e_psf_ratio:.2f} times the aperture amplitude"]
    else:
        out = [f"blend: PSF amplitude {b.psf_ratio:.2f} times the aperture amplitude"]
    if isinstance(b.source, str) and b.source:
        out.append(f"stronger in {b.source} {b.source_sep:.1f} arcsec away (F146 {b.source_mag:.1f})")
    return out


def merge(args):
    L = pd.read_csv(f"{args.eye}/labels.csv")
    B = pd.read_csv(f"{args.eye}/blends.csv").set_index("name")
    names = pd.concat([pd.read_csv(f).assign(sheet="var") for f in glob.glob(f"{args.shapes}/var_*.csv")]
                      + [pd.read_csv(f"{args.shapes}/dip.csv").assign(sheet="dip")]).set_index(["sheet", "panel"]).name
    text = "".join(open(f).read() for f in sorted(glob.glob(f"{args.shapes}/labels_*.txt")))
    S = pd.read_csv(io.StringIO(text), header=None, names=["sheet", "panel", "cls", "conf", "period", "note"])
    changed = {}
    for r in S.itertuples():
        b = B.loc[names[(r.sheet, r.panel)]]
        i = L.index[(L.sheet_file == b.sheet_file) & (L.panel == b.panel)][0]
        # the measured amplitude ratio replaces what the shape note says of the PSF flux
        chunks = [c for c in str(r.note).split("; ") if not re.search(r"PSF|orange", c)]
        new = ["ccd artifact" if b.n_echo >= SYSTEMATIC else r.cls, r.conf, r.period, "; ".join(chunks + leak_note(b))]
        if list(L.loc[i, ["light_curve_class", "confidence", "period", "note"]]) != new:
            L.loc[i, ["light_curve_class", "confidence", "period", "note"]] = new
            changed.setdefault(b.sheet_file, []).append(b.panel)
    L.to_csv(f"{args.eye}/labels.csv", index=False)
    for k, v in changed.items():
        print(k, *sorted(v))
    print(len(S), "shape labels;", sum(map(len, changed.values())), "changed", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    for a in ("eye", "picks", "stats", "lc"):
        m.add_argument(a)
    g = sub.add_parser("merge")
    g.add_argument("eye")
    g.add_argument("shapes")
    args = ap.parse_args()
    measure(args) if args.cmd == "measure" else merge(args)


if __name__ == "__main__":
    main()
