"""Baseline light-curve classifier: XGBoost on SCOPE features of the eye-labelled stars.

    python classifier/train_baseline.py STARS_CSV FEATURES_PARQUET OUT_DIR [--folds 5] [--min-class 30]

STARS_CSV is training_set.py output and FEATURES_PARQUET the generate-features-rubin output for the
export_l2_scope.py file of the same stars, whose _id is the row in STARS_CSV. Classes with fewer than --min-class
stars are left out. Every star is predicted by the fold model that did not train on it, and the predictions are
scored against the eye labels and, for stars with an OGLE-IV match, against the OGLE type. A model trained on all
stars is saved for use on new stars.

OUT_DIR gets predictions.csv (name, label, blend, ogle, pred, p_<class>), importance.csv, model.json and
report.txt, which is also printed.
"""
import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# Columns that carry no light-curve information here: identifiers, other surveys' bands, ZTF alerts,
# and the ranks 2 to 50 of each periodogram, which add noise and little else
DROP = re.compile(r"^(_id|ra|dec|filter|survey|n_f146|n_[ugrizy]|wstd_[ugrizy]|n_ztf_alerts|mean_ztf_alert_braai|dmdt"
                  r"|family_best_algo|(period|significance)_\d+_\w+)$")

# Eye classes that agree with each OGLE-IV type; ELL looks sinusoidal, and Cepheid periods of days span the blocks
OGLE_OK = {
    "ECL": {"EA", "EB", "EW"},
    "ELL": {"EW", "sinusoidal"},
    "RRLYR": {"sawtooth", "sinusoidal"},
    "DSCT": {"sawtooth", "sinusoidal"},
    "CEP": {"sawtooth", "sinusoidal", "long timescale"},
    "T2CEP": {"sawtooth", "sinusoidal", "long timescale"},
}


def model(n_class, seed=0):
    return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5,
                         tree_method="hist", objective="multi:softprob", num_class=n_class, n_jobs=8,
                         random_state=seed)


def ogle_table(df, col):
    """Share of OGLE-matched stars whose class in col agrees with the OGLE type, per type."""
    t = df[df.ogle.notna()].assign(type=lambda d: d.ogle.str.split().str[0])
    t["ok"] = [c in OGLE_OK.get(ty, set()) for c, ty in zip(t[col], t.type)]
    t["nonvar"] = t[col] == "non-variable"
    g = t.groupby("type").agg(n=("ok", "size"), agree=("ok", "mean"), called_nonvariable=("nonvar", "mean"))
    g.loc["all"] = [len(t), t.ok.mean(), t.nonvar.mean()]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stars")
    ap.add_argument("features")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-class", type=int, default=30)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    S = pd.read_csv(args.stars)
    F = pd.read_parquet(args.features).set_index("_id").sort_index()
    print(f"features for {len(F)} of {len(S)} stars")
    S = S.loc[F.index]
    cols = [c for c in F.columns if not DROP.match(c) and pd.api.types.is_numeric_dtype(F[c]) and F[c].nunique() > 1]
    X = F[cols].astype(np.float32)

    counts = S.label.value_counts()
    classes = sorted(counts.index[counts >= args.min_class])
    keep = S.label.isin(classes).values
    S, X = S[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    y = S.label.map({c: i for i, c in enumerate(classes)}).values
    w = compute_sample_weight("balanced", y)

    prob = np.zeros((len(S), len(classes)))
    for k, (tr, te) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=0).split(X, y)):
        m = model(len(classes), seed=k)
        m.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        prob[te] = m.predict_proba(X.iloc[te])
    S["pred"] = np.array(classes)[prob.argmax(1)]
    for i, c in enumerate(classes):
        S[f"p_{c}"] = prob[:, i].round(4)

    lines = [f"{len(S)} stars, {len(cols)} features, {args.folds}-fold out-of-fold predictions", ""]
    lines.append(classification_report(S.label, S.pred, labels=classes, digits=3, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(S.label, S.pred, labels=classes), index=classes, columns=classes)
    lines += ["rows eye label, columns prediction", cm.to_string(), ""]
    var = S.label != "non-variable"
    auc = roc_auc_score(var, 1 - S["p_non-variable"])
    lines.append(f"variable vs non-variable: ROC AUC {auc:.4f}; labelled variables called non-variable "
                 f"{(S.pred[var] == 'non-variable').mean():.3f}; non-variables called variable "
                 f"{(S.pred[~var] != 'non-variable').mean():.3f}")
    for conf in ("high", "medium", "low"):
        S_c = S[S.confidence == conf]
        if len(S_c):
            lines.append(f"macro F1 on {conf}-confidence eye labels ({len(S_c)}): "
                         f"{f1_score(S_c.label, S_c.pred, labels=sorted(set(S_c.label)), average='macro', zero_division=0):.3f}")
    lines += ["", "OGLE-IV check (share of matches whose class agrees with the OGLE type)",
              "eye labels:", ogle_table(S, "label").round(3).to_string(),
              "classifier:", ogle_table(S, "pred").round(3).to_string()]
    o = S[S.ogle.notna()]
    lines += ["", "OGLE type against prediction", pd.crosstab(o.ogle, o.pred).to_string()]
    b = S[S.blend.notna()]
    if len(b):
        lines.append(f"\nblends ({len(b)}): prediction agrees with the eye shape for {(b.pred == b.label).mean():.3f}")
    report = "\n".join(lines)
    print(report)
    (args.out / "report.txt").write_text(report + "\n")

    m = model(len(classes))
    m.fit(X, y, sample_weight=w)
    m.save_model(args.out / "model.json")
    (args.out / "classes.json").write_text(json.dumps({"classes": classes, "features": cols}, indent=1))
    imp = pd.Series(m.get_booster().get_score(importance_type="gain")).reindex(cols).fillna(0)
    imp.sort_values(ascending=False).rename("gain").to_csv(args.out / "importance.csv", index_label="feature")
    S.drop(columns=[c for c in S.columns if c in ("star0", "star1")]).to_csv(args.out / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
