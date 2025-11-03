import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score

import sys
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from OptIForest.detectors.opt_iforest import OptIForest


def evaluate_scores(y_true, y_score):
    return (
        float(roc_auc_score(y_true, y_score)),
        float(average_precision_score(y_true, y_score))
    )


def load_iris_anomaly(csv_path):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Class"]).values
    y = df["Class"].values
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results/iris_results.json")
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    X, y = load_iris_anomaly(args.csv)
    results = {}

    # ===== iForest baseline =====
    t0 = time.time()
    iforest = IsolationForest(
        n_estimators=args.n_estimators,
        contamination="auto",
        random_state=args.seed,
        n_jobs=-1
    )
    iforest.fit(X)
    s_if = -iforest.score_samples(X)  # higher = more anomalous
    rt_if = time.time() - t0
    auc_if, apr_if = evaluate_scores(y, s_if)
    results["iForest"] = {"AUC_ROC": auc_if, "AUC_PR": apr_if, "runtime_sec": rt_if}

    # ===== OptIForest =====
    t0 = time.time()
    optif = OptIForest(
        lsh_family="L2OPT",
        num_trees=args.n_estimators,
        threshold=200,   # speed-friendly default
        branch=0,
        granularity=1
    )
    optif.fit(X)
    s_opt = -optif.decision_function(X)  # invert score
    rt_opt = time.time() - t0
    auc_opt, apr_opt = evaluate_scores(y, s_opt)
    results["OptIForest"] = {"AUC_ROC": auc_opt, "AUC_PR": apr_opt, "runtime_sec": rt_opt}

    # ===== Save results =====
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()