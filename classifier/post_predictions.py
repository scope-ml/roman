"""Post the baseline classifier's predictions to a SkyPortal group as ML classifications.

    export SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=...
    python classifier/post_predictions.py PREDICTIONS_CSV [--group 107] [--taxonomy 3] [--min-prob 0.1]
        [--origin ORIGIN] [--shard K N]

PREDICTIONS_CSV is train_baseline.py output, whose class probabilities for each star come from the fold model that
did not train on it, or predict.py output for stars outside the training set. Each star that is a source in the
group gets every class with probability of at least --min-prob, in the SCoPe taxonomy, marked ml, with origin
--origin and without the poster's vote. Reruns bring posted classes in line with the predictions: they post missing
classes, correct changed probabilities, remove classes of this origin that the predictions no longer give, and
clear duplicates and votes that a failed request left.
--shard K N handles every Nth star from the Kth, so N runs can share the list (orcus allows about three).
"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/eyelabels")
from post_orcus import call, session  # noqa: E402

ORIGIN = "scope xgboost baseline 2026-12-11"  # default --origin


def group_classes(base, s, group, origin):
    """Every source of the group, with its classifications of this origin."""
    out, page = {}, 1
    while True:
        d = call(base, s, "GET", "/api/sources", params=dict(group_ids=group, numPerPage=500, pageNumber=page))
        for src in d["sources"]:
            out[src["id"]] = [c for c in src.get("classifications", []) if c.get("origin") == origin]
        if page * 500 >= d["totalMatches"]:
            return out
        page += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("predictions")
    ap.add_argument("--group", type=int, default=107)
    ap.add_argument("--taxonomy", type=int, default=3)
    ap.add_argument("--min-prob", type=float, default=0.1)
    ap.add_argument("--origin", default=ORIGIN)
    ap.add_argument("--shard", type=int, nargs=2, metavar=("K", "N"))
    args = ap.parse_args()

    P = pd.read_csv(args.predictions).set_index("name")
    probs = P.filter(like="p_").rename(columns=lambda c: c[2:])
    base, s = session()
    have_all = group_classes(base, s, args.group, args.origin)
    names = [n for n in probs.index if n in have_all]
    print(f"{len(names)} of {len(probs)} stars are sources in group {args.group}")
    if args.shard:
        names = names[args.shard[0]::args.shard[1]]

    n = dict(posted=0, updated=0, removed=0, votes=0)
    for name in names:
        want = {c: round(float(p), 3) for c, p in probs.loc[name].items() if p >= args.min_prob}
        have = {}
        for c in have_all[name]:
            if c["classification"] in have:
                call(base, s, "DELETE", f"/api/classification/{c['id']}")
                n["removed"] += 1
                continue
            have[c["classification"]] = c
            if c.get("votes"):
                call(base, s, "DELETE", f"/api/classification/votes/{c['id']}")
                n["votes"] += 1
        for cls, prob in want.items():
            if cls in have:
                if abs(have[cls]["probability"] - prob) > 1e-6:
                    call(base, s, "PUT", f"/api/classification/{have[cls]['id']}", json=dict(probability=prob))
                    n["updated"] += 1
                continue
            cid = call(base, s, "POST", "/api/classification", json=dict(
                obj_id=name, classification=cls, taxonomy_id=args.taxonomy, probability=prob,
                group_ids=[args.group], ml=True, origin=args.origin))["classification_id"]
            # The API adds the poster's upvote; a model's prediction is not the poster's vote
            call(base, s, "DELETE", f"/api/classification/votes/{cid}")
            n["posted"] += 1
        for cls in set(have) - set(want):
            call(base, s, "DELETE", f"/api/classification/{have[cls]['id']}")
            n["removed"] += 1
    print(n)


if __name__ == "__main__":
    main()
