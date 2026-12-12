"""Apply a train_baseline.py model to the stars of a feature table.

    python classifier/predict.py MODEL_DIR FEATURES_PARQUET OUT_CSV [--name-col name] [--batch 50000]

MODEL_DIR holds model.json and classes.json from train_baseline.py. FEATURES_PARQUET needs the model's feature
columns, computed the same way as the training features, and a column of star names. OUT_CSV gets name, pred and
p_<class> for every row.
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model_dir", type=pathlib.Path)
    ap.add_argument("features")
    ap.add_argument("out")
    ap.add_argument("--name-col", default="name")
    ap.add_argument("--batch", type=int, default=50000)
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "classes.json").read_text())
    classes, cols = cfg["classes"], cfg["features"]
    m = XGBClassifier()
    m.load_model(args.model_dir / "model.json")
    F = pd.read_parquet(args.features, columns=[args.name_col] + cols)
    prob = np.vstack([m.predict_proba(F[cols].iloc[i:i + args.batch].astype(float))
                      for i in range(0, len(F), args.batch)])
    out = pd.DataFrame(prob.round(4), columns=[f"p_{c}" for c in classes])
    out.insert(0, "pred", np.array(classes)[prob.argmax(1)])
    out.insert(0, "name", F[args.name_col].values)
    out.to_csv(args.out, index=False)
    print(len(out), "stars;", out.pred.value_counts().to_dict())


if __name__ == "__main__":
    main()
