"""List the stars of a SkyPortal group whose eye-label class differs from the baseline classifier's.

    export SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=...
    python classifier/disagreements.py OUT_CSV [--group 107] [--predictions PREDICTIONS_CSV]

Compares each star's eye-label shape class with the most probable class the baseline posted, and
writes one row per disagreement with links to orcus and Fritz. Priority 1 marks a high-confidence
eye label against a baseline probability of at least 0.7, priority 2 one of the two, priority 3
neither. The vote columns sum the up and down votes on each label, so reruns show which stars have
been reviewed. --predictions adds the F146 magnitude and OGLE-IV type from train_baseline.py output.
"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/eyelabels")
from post_orcus import call, session  # noqa: E402

EYE = "claude eye-label 2026-12-10"
XGB = "scope xgboost baseline 2026-12-11"
# The baseline's classes; the eye labels add tags such as Delta Scu and blend beside one of these
SHAPES = {"EA", "EB", "EW", "ccd artifact", "long timescale", "non-variable", "periodic", "sawtooth", "sinusoidal"}
CONFIDENCE = {0.9: "high", 0.7: "medium", 0.5: "low"}


def net_votes(c):
    return sum(v.get("vote", 0) for v in c.get("votes") or [])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--group", type=int, default=107)
    ap.add_argument("--predictions")
    args = ap.parse_args()

    base, s = session()
    rows, page = [], 1
    while True:
        d = call(base, s, "GET", "/api/sources", params=dict(group_ids=args.group, numPerPage=500, pageNumber=page))
        for src in d["sources"]:
            cls = src.get("classifications", [])
            eye = [c for c in cls if c.get("origin") == EYE]
            shape = [c for c in eye if c["classification"] in SHAPES]
            xgb = {c["classification"]: c for c in cls if c.get("origin") == XGB}
            if len(shape) != 1 or not xgb:
                continue
            e = shape[0]
            top = max(xgb, key=lambda k: xgb[k]["probability"])
            if top == e["classification"]:
                continue
            rows.append(dict(
                name=src["id"], ra=round(src["ra"], 5), dec=round(src["dec"], 5),
                eye_label=e["classification"],
                eye_confidence=CONFIDENCE.get(round(e["probability"], 1), e["probability"]),
                eye_tags="; ".join(sorted(c["classification"] for c in eye if c["classification"] not in SHAPES)),
                xgb_class=top, xgb_prob=round(xgb[top]["probability"], 3),
                xgb_prob_of_eye_label=round(xgb[e["classification"]]["probability"], 3) if e["classification"] in xgb else 0.0,
                eye_votes=net_votes(e), xgb_votes=net_votes(xgb[top]),
            ))
        if page * 500 >= d["totalMatches"]:
            break
        page += 1

    x = pd.DataFrame(rows).set_index("name")
    if args.predictions:
        x = x.join(pd.read_csv(args.predictions, usecols=["name", "mag", "ogle"]).set_index("name"))
    x["pair"] = [" vs ".join(sorted(p)) for p in zip(x.eye_label, x.xgb_class)]
    x["priority"] = 3 - x.eye_confidence.eq("high").astype(int) - x.xgb_prob.ge(0.7).astype(int)
    x["orcus"] = "https://orcusgate.org/source/" + x.index
    x["fritz"] = "https://fritz.science/source/" + x.index
    x = x.sort_values(["priority", "pair", "xgb_prob"], ascending=[True, True, False])
    first = ["priority", "pair", "eye_label", "eye_confidence", "xgb_class", "xgb_prob", "xgb_prob_of_eye_label"]
    x[first + [c for c in x.columns if c not in first]].to_csv(args.out)
    print(f"{len(x)} disagreements in group {args.group}, by priority {x.priority.value_counts().sort_index().to_dict()}")
    print(x.pair.value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
