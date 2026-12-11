"""Post eye labels to a SkyPortal group as classifications and annotations, or rewrite posted notes.

    export SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=...
    python eyelabels/post_orcus.py dip|per|cut EYE_DIR [--shard K N] [--skip NAMES_FILE] [--update-notes [PANELS_FILE]]

EYE_DIR holds labels.csv (sheet_file, panel, light_curve_class, confidence, period, note) and the sheet tables
{kind}.csv that map panels to source names. Each star gets a classification in the SCoPe taxonomy at probability
0.9, 0.7 or 0.5 for high, medium or low confidence, marked ml and without the poster's vote, and an annotation
with the class, confidence, sheet, panel and note; for per and cut also the period in hours, twice the posted one
when the label's period is "alternative". Reruns skip what is posted. --shard K N posts every Nth label from the
Kth, so N runs can share the list (orcus allows about three); --skip leaves out stars that are not sources in the group. --update-notes
rewrites the note of posted annotations that differ from labels.csv, for every label or the panels in
PANELS_FILE.
"""
import argparse
import os
import time

import pandas as pd
import requests

ORIGIN, ANN = "claude eye-label 2026-12-10", "roman_eye_2026_12_10"
CONF = {"high": 0.9, "medium": 0.7, "low": 0.5}
BY = {"dip": "Claude (AI), by eye, from the light curve, a zoom on the deepest dip with the other flux overlaid, "
             "and the fold and periodogram of a box-least-squares search",
      "var": "Claude (AI), by eye, from the light curve, the fold at the Lomb-Scargle period with the other "
             "flux overlaid, the fold at twice that period and the periodogram"}


def session():
    s = requests.Session()
    s.headers["Authorization"] = "token " + os.environ["SKYPORTAL_TOKEN"]
    return os.environ.get("SKYPORTAL_URL", "https://orcusgate.org").rstrip("/"), s


def call(base, s, method, path, **kw):
    waits = iter((2, 4, 8, 16, 32, 60, 120, 240))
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["dip", "per", "cut"])
    ap.add_argument("eye")
    ap.add_argument("--shard", nargs=2, type=int)
    ap.add_argument("--skip")
    ap.add_argument("--update-notes", nargs="?", const="", default=None)
    ap.add_argument("--group", type=int, default=107)
    ap.add_argument("--taxonomy", type=int, default=3)
    args = ap.parse_args()
    base, s = session()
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

    print(len(L), args.kind, "labels")
    n = 0
    for r in L.itertuples():
        have = {c["classification"] for c in call(base, s, "GET", f"/api/sources/{r.name}/classifications") if c.get("origin") == ORIGIN}
        if r.light_curve_class not in have:
            cid = call(base, s, "POST", "/api/classification", json=dict(
                obj_id=r.name, classification=r.light_curve_class, taxonomy_id=args.taxonomy, probability=CONF[r.confidence],
                group_ids=[args.group], ml=True, origin=ORIGIN))["classification_id"]
            # The API adds the poster's upvote; eye labels are not the poster's votes
            call(base, s, "DELETE", f"/api/classification/votes/{cid}")
            n += 1
        if not any(a["origin"] == ANN for a in call(base, s, "GET", f"/api/sources/{r.name}/annotations")):
            data = dict(light_curve_class=r.light_curve_class, light_curve_confidence=r.confidence, flux=r.flux, route=r.route,
                        sheet=f"{args.kind}_{int(r.sheet):02d}", panel=int(r.panel), note=r.note)
            if args.kind != "dip":
                data["period_h"] = round(float(r.period_h) * (2 if r.period == "alternative" else 1), 3)
            data["labelled_by"] = BY["dip" if args.kind == "dip" else "var"]
            call(base, s, "POST", f"/api/sources/{r.name}/annotations", json=dict(origin=ANN, data=data, group_ids=[args.group]))
    print("classifications posted:", n)


if __name__ == "__main__":
    main()
