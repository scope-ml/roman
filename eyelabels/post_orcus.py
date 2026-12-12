"""Post eye labels to a SkyPortal group as classifications and annotations, or rewrite posted notes.

    export SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=...
    python eyelabels/post_orcus.py dip|per|cut EYE_DIR [--shard K N] [--skip NAMES_FILE] [--update-notes [PANELS_FILE]]
                                                      [--relabel [PANELS_FILE]]
    python eyelabels/post_orcus.py psf|ap|fold EYE_DIR --update-notes [PANELS_FILE]
    python eyelabels/post_orcus.py types EYE_DIR [--shard K N] [--skip NAMES_FILE] [--names NAMES_FILE]

EYE_DIR holds labels.csv (sheet_file, panel, light_curve_class, confidence, period, note) and the sheet tables
{kind}.csv that map panels to source names. Each star gets a classification in the SCoPe taxonomy at probability
0.9, 0.7 or 0.5 for high, medium or low confidence, marked ml and without the poster's vote, and an annotation
with the class, confidence, sheet, panel and note; for per and cut also the period in hours (period_h) and days
(period), twice the posted one when the label's period is "alternative". A star that blends.py measure keeps as a
blend also gets the class blend at its blend_probability, and the annotation records the PSF to aperture amplitude
ratio. Reruns skip what is posted. --shard K N posts every Nth label from the Kth, so N runs can share the list
(orcus allows about three); --skip leaves out stars that are not sources in the group.

--update-notes rewrites the note of posted annotations that differ from labels.csv, for every label or the panels
in PANELS_FILE. --relabel brings the classes (other than the intrinsic ones) and annotation of posted labels in
line with labels.csv and blends.csv, posting, correcting and removing classes as needed.

types posts EYE_DIR/types.csv (variable_types.py retag), the intrinsic classes beside each star's shape class, the
same way; it corrects the probability of one already posted and removes intrinsic classes of ours that types.csv
no longer gives a star, for its stars and those in --names.
"""
import argparse
import os
import time

import pandas as pd
import requests

ORIGIN, ANN = "claude eye-label 2026-12-10", "roman_eye_2026_12_10"
CONF = {"high": 0.9, "medium": 0.7, "low": 0.5}
INTRINSIC = {"Delta Scu", "RR Lyrae", "RR Lyrae ab", "RR Lyrae c", "RR Lyrae d", "Cepheid", "F", "O", "Cepheid type-II",
             "BL Her", "W Virginis", "RV Tau"}
BY = {"dip": "Claude (AI), by eye, from the light curve, a zoom on the deepest dip with the other flux overlaid, "
             "and the fold and periodogram of a box-least-squares search",
      "var": "Claude (AI), by eye, from the light curve, the fold at the Lomb-Scargle period with the other "
             "flux overlaid, the fold at twice that period and the periodogram"}


def session():
    s = requests.Session()
    s.headers["Authorization"] = "token " + os.environ["SKYPORTAL_TOKEN"]
    return os.environ.get("SKYPORTAL_URL", "https://orcusgate.org").rstrip("/"), s


def call(base, s, method, path, **kw):
    # orcus can be away for over ten minutes at a time, so server errors are retried for about half an hour
    waits = iter((2, 4, 8, 16, 32, 60, 120, 240, 300, 300, 300, 300, 300))
    n429 = 0
    while True:
        try:
            r = s.request(method, base + path, timeout=120, **kw)
        except requests.exceptions.RequestException:
            r = None
        # nginx rate-limits per client without Retry-After; a short fixed wait keeps parallel runs at the limit,
        # where growing waits leave them idle
        if r is not None and r.status_code == 429 and n429 < 400:
            n429 += 1
            time.sleep(1.5)
            continue
        if r is None or r.status_code in (500, 502, 503, 504):
            wait = next(waits, None)
            if wait is None:
                raise RuntimeError(f"{method} {path}: still failing")
            time.sleep(wait)
            continue
        out = r.json()
        if out.get("status") != "success":
            raise RuntimeError(f"{method} {path}: {str(out)[:300]}")
        return out.get("data")


def load_blends(eye, kind):
    """blends.py measure results for this kind, by panel."""
    if not os.path.exists(f"{eye}/blends.csv"):
        return {}
    b = pd.read_csv(f"{eye}/blends.csv")
    return {r.panel: r for r in b[b.sheet_file == kind].itertuples()}


def wanted(r, blends):
    """Our classes for a label: its shape class, and blend beside it when blends.py keeps the star as a blend."""
    out = {r.light_curve_class: CONF[r.confidence]}
    b = blends.get(r.panel)
    if b is not None and pd.notna(b.blend_probability) and r.light_curve_class != "blend":
        out["blend"] = float(b.blend_probability)
    return out


def annotation(r, kind, blends):
    data = dict(light_curve_class=r.light_curve_class, light_curve_confidence=r.confidence, flux=r.flux, route=r.route,
                sheet=f"{kind}_{int(r.sheet):02d}", panel=int(r.panel), note=r.note)
    if kind != "dip":
        data["period_h"] = round(float(r.period_h) * (2 if r.period == "alternative" else 1), 3)
        # SkyPortal's period box reads "period" in days, and without it takes any "period_" key as days
        data["period"] = round(data["period_h"] / 24, 6)
    if r.panel in blends:
        data["psf_to_aperture_amplitude"] = float(blends[r.panel].psf_ratio)
    data["labelled_by"] = BY["dip" if kind == "dip" else "var"]
    return data


def post_class(base, s, args, name, cls, prob):
    cid = call(base, s, "POST", "/api/classification", json=dict(
        obj_id=name, classification=cls, taxonomy_id=args.taxonomy, probability=prob,
        group_ids=[args.group], ml=True, origin=ORIGIN))["classification_id"]
    # The API adds the poster's upvote; eye labels are not the poster's votes
    call(base, s, "DELETE", f"/api/classification/votes/{cid}")


def post_types(base, s, args):
    T = pd.read_csv(f"{args.eye}/types.csv")
    want = {n: dict(zip(g.classification, g.probability)) for n, g in T.groupby("name")}
    names = sorted(set(want) | set(open(args.names).read().split() if args.names else []))
    if args.shard:
        names = names[args.shard[0]::args.shard[1]]
    if args.skip:
        names = [n for n in names if n not in set(open(args.skip).read().split())]
    print(len(names), "stars")
    n = dict(posted=0, updated=0, removed=0)
    for name in names:
        have = {c["classification"]: c for c in call(base, s, "GET", f"/api/sources/{name}/classifications")
                if c.get("origin") == ORIGIN and c["classification"] in INTRINSIC}
        for cls, prob in want.get(name, {}).items():
            if cls in have:
                if abs(have[cls]["probability"] - prob) > 1e-6:
                    call(base, s, "PUT", f"/api/classification/{have[cls]['id']}", json=dict(probability=prob))
                    n["updated"] += 1
                continue
            post_class(base, s, args, name, cls, prob)
            n["posted"] += 1
        for cls in set(have) - set(want.get(name, {})):
            call(base, s, "DELETE", f"/api/classification/{have[cls]['id']}")
            n["removed"] += 1
    print(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["dip", "per", "cut", "psf", "ap", "fold", "types"])
    ap.add_argument("eye")
    ap.add_argument("--shard", nargs=2, type=int)
    ap.add_argument("--skip")
    ap.add_argument("--names")
    ap.add_argument("--update-notes", nargs="?", const="", default=None)
    ap.add_argument("--relabel", nargs="?", const="", default=None)
    ap.add_argument("--group", type=int, default=107)
    ap.add_argument("--taxonomy", type=int, default=3)
    args = ap.parse_args()
    base, s = session()
    if args.kind == "types":
        return post_types(base, s, args)
    L = pd.read_csv(f"{args.eye}/labels.csv")
    L = L[L.sheet_file == args.kind].merge(pd.read_csv(f"{args.eye}/{args.kind}.csv"), on="panel")
    # Shard before dropping skipped stars, so every run's share stays fixed
    if args.shard:
        L = L.iloc[args.shard[0]::args.shard[1]]
    if args.skip:
        L = L[~L.name.isin(open(args.skip).read().split())]

    if args.update_notes is not None:
        if args.update_notes:
            L = L[L.panel.isin([int(v) for v in open(args.update_notes).read().split()])]
        n = 0
        for r in L.itertuples():
            a = [x for x in call(base, s, "GET", f"/api/sources/{r.name}/annotations") if x["origin"] == ANN]
            if a and a[0]["data"].get("note") != r.note:
                call(base, s, "PUT", f"/api/sources/{r.name}/annotations/{a[0]['id']}", json=dict(data=a[0]["data"] | {"note": r.note}, origin=ANN))
                n += 1
        print("notes updated:", n, "of", len(L))
        return

    if args.kind in ("psf", "ap", "fold"):
        raise SystemExit("psf, ap and fold labels are posted by name from the Fritz list; only --update-notes here")
    blends = load_blends(args.eye, args.kind)
    if args.relabel is not None:
        if args.relabel:
            L = L[L.panel.isin([int(v) for v in open(args.relabel).read().split()])]
        n = dict(posted=0, updated=0, removed=0, annotations=0)
        for r in L.itertuples():
            want = wanted(r, blends)
            have = {c["classification"]: c for c in call(base, s, "GET", f"/api/sources/{r.name}/classifications")
                    if c.get("origin") == ORIGIN and c["classification"] not in INTRINSIC}
            for cls, prob in want.items():
                if cls not in have:
                    post_class(base, s, args, r.name, cls, prob)
                    n["posted"] += 1
                elif abs(have[cls]["probability"] - prob) > 1e-6:
                    call(base, s, "PUT", f"/api/classification/{have[cls]['id']}", json=dict(probability=prob))
                    n["updated"] += 1
            for cls in set(have) - set(want):
                call(base, s, "DELETE", f"/api/classification/{have[cls]['id']}")
                n["removed"] += 1
            a = [x for x in call(base, s, "GET", f"/api/sources/{r.name}/annotations") if x["origin"] == ANN]
            data = annotation(r, args.kind, blends)
            if a and {k: a[0]["data"].get(k) for k in data} != data:
                call(base, s, "PUT", f"/api/sources/{r.name}/annotations/{a[0]['id']}", json=dict(data=a[0]["data"] | data, origin=ANN))
                n["annotations"] += 1
        print(len(L), "labels;", n)
        return

    print(len(L), args.kind, "labels")
    n = 0
    for r in L.itertuples():
        have = {c["classification"] for c in call(base, s, "GET", f"/api/sources/{r.name}/classifications") if c.get("origin") == ORIGIN}
        for cls, prob in wanted(r, blends).items():
            if cls not in have:
                post_class(base, s, args, r.name, cls, prob)
                n += 1
        if not any(a["origin"] == ANN for a in call(base, s, "GET", f"/api/sources/{r.name}/annotations")):
            data = annotation(r, args.kind, blends)
            call(base, s, "POST", f"/api/sources/{r.name}/annotations", json=dict(origin=ANN, data=data, group_ids=[args.group]))
    print("classifications posted:", n)


if __name__ == "__main__":
    main()
