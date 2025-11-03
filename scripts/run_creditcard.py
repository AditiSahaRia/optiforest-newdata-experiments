import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score

import sys, os 
REPO_ROOT = os.path.dirnames_opt = optif.decision_function(X_test)(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from OptIForest.detectors.opt_iforest import OptIForest

def evaluate_scores(y_true, y_score):
    return (
        float(roc_auc_score(y_true, y_score)),
        float(average_precision_score(y_true, y_score))
    )

def load_creditcard(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    X_train = train.drop(columns=["Class"]).values
    y_train = train["Class"].values
    X_test = test.drop(columns=["Class"]).values
    y_test = test["Class"].values
    return X_train, y_train, X_test, y_test

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--out", default="results/creditcard_results.json")
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    X_train, y_train, X_test, y_test = load_creditcard(args.train_csv, args.test_csv)
    results = {}

    # ---- iForest baseline ----
    t0 = time.time()
    iforest = IsolationForest(
        n_estimators=args.n_estimators, contamination="auto",
        random_state=args.seed, n_jobs=-1
    )
    iforest.fit(X_train)
    s_if = -iforest.score_samples(X_test)
    rt_if = time.time() - t0
    auc_if, apr_if = evaluate_scores(y_test, s_if)
    results["iForest"] = {"AUC_ROC": auc_if, "AUC_PR": apr_if, "runtime_sec": rt_if}

    # ---- OptIForest ----
    t0 = time.time()
    optif = OptIForest(
        lsh_family="L2OPT",
        num_trees=args.n_estimators,
        threshold=403,
        branch=0,
        granularity=1
    )
    optif.fit(X_train)
    s_opt = optif.decision_function(X_test)
    rt_opt = time.time() - t0
    auc_opt, apr_opt = evaluate_scores(y_test, s_opt)
    results["OptIForest"] = {"AUC_ROC": auc_opt, "AUC_PR": apr_opt, "runtime_sec": rt_opt}

    # ---- Save ----
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {args.out}")

if __name__ == "__main__":
    main()