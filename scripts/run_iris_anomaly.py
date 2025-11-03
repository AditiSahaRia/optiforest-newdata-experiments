#!/usr/bin/env python3
import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import IsolationForest

# OptIForest import from the authors' repo (installed via requirements.txt)
try:
    from optiforest import OptIForest
except Exception as e:
    raise SystemExit("OptIForest not installed. Did you run: pip install -r requirements.txt ?") from e

def evaluate_scores(y_true, scores):
    # y_true: 0=normal, 1=anomaly. iForest/OptIForest use 'higher = more anomalous'
    auc_roc = roc_auc_score(y_true, scores)
    auc_pr  = average_precision_score(y_true, scores)
    return float(auc_roc), float(auc_pr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to iris_anomaly.csv (from your data repo)")
    ap.add_argument("--seed", type=int, default=48795291)
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--out", default="results/iris_results.json")
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    df = pd.read_csv(args.csv)
    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' column with 0/1 labels.")
    X = df.drop(columns=["Class"]).values
    y = df["Class"].values.astype(int)

    results = {}

    # ----------------- iForest -----------------
    rng = np.random.RandomState(args.seed)
    t0 = time.time()
    iforest = IsolationForest(
        n_estimators=args.n_estimators,
        contamination=float(y.mean()) if y.mean() > 0 else "auto",
        random_state=rng,
        n_jobs=-1,
    )
    iforest.fit(X)
    s_if = -iforest.score_samples(X)  # higher is more anomalous
    rt_if = time.time() - t0
    auc_if, apr_if = evaluate_scores(y, s_if)
    results["iForest"] = {"AUC_ROC": auc_if, "AUC_PR": apr_if, "runtime_sec": rt_if}

    # ----------------- OptIForest -----------------
    rng = np.random.RandomState(args.seed)
    t0 = time.time()
    optif = OptIForest(
        n_estimators=args.n_estimators,
        random_state=rng,
        # typical good defaults; leave small for quick demo
        branching="poisson",      # expected branching ~ e
        distortion_eps=0.1,       # epsilon threshold
        n_jobs=-1,
    )
    optif.fit(X)
    s_opt = optif.decision_function(X)  # higher is more anomalous
    rt_opt = time.time() - t0
    auc_opt, apr_opt = evaluate_scores(y, s_opt)
    results["OptIForest"] = {"AUC_ROC": auc_opt, "AUC_PR": apr_opt, "runtime_sec": rt_opt}

    # Save + print
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {args.out}")
    
if __name__ == "__main__":
    main()
