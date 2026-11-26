# src/threshold_sweep.py
"""
Sweep decision thresholds on the champion model and log each to MLflow.

Since the LogReg is well-calibrated, moving the threshold directly trades
precision for recall. This is the cheapest way to raise recall for a
screening use case — no retraining required.

Each threshold is logged as a separate MLflow run under 'diabetes-threshold'
so the UI shows the trade-off curve side by side.
"""
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from src.preprocess import load_and_clean

MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT = "diabetes-threshold"
MODEL_NAME = "diabetes-risk-model"
ALIAS      = "champion"


def main():
    mlflow.set_tracking_uri(MLFLOW_URI)

    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT)
    mlflow.set_experiment(EXPERIMENT)

    # Load the champion from the registry
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    mv = MlflowClient(tracking_uri=MLFLOW_URI).get_model_version_by_alias(
        MODEL_NAME, ALIAS
    )

    # Same split as training → consistent comparison
    df = load_and_clean()
    X = df.drop(columns="Outcome")
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    proba = model.predict_proba(X_test)[:, 1]

    print(f"\nChampion: {MODEL_NAME} v{mv.version}\n")
    print(f"{'thresh':>7}  {'accuracy':>9}  {'precision':>10}  "
          f"{'recall':>7}  {'f1':>7}  {'TP':>4}  {'FP':>4}  {'FN':>4}")
    print("-" * 70)

    best = {"recall": 0.0, "thresh": 0.5, "f1": 0.0}
    for thresh in [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]:
        y_pred = (proba >= thresh).astype(int)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        tp = int(((y_test == 1) & (y_pred == 1)).sum())
        fp = int(((y_test == 0) & (y_pred == 1)).sum())
        fn = int(((y_test == 1) & (y_pred == 0)).sum())

        print(f"{thresh:>7.2f}  {acc:>9.3f}  {prec:>10.3f}  "
              f"{rec:>7.3f}  {f1:>7.3f}  {tp:>4d}  {fp:>4d}  {fn:>4d}")

        with mlflow.start_run(run_name=f"threshold-{thresh:.2f}"):
            mlflow.log_params({
                "threshold": thresh,
                "source_model": f"{MODEL_NAME}@v{mv.version}",
            })
            mlflow.log_metrics({
                "accuracy": acc, "precision": prec, "recall": rec,
                "f1": f1, "roc_auc": roc_auc_score(y_test, proba),
                "true_positives": tp, "false_positives": fp,
                "false_negatives": fn,
            })

        if rec > best["recall"]:
            best = {"recall": rec, "thresh": thresh, "f1": f1}

    print("\n" + "=" * 70)
    print(f"Highest recall at threshold {best['thresh']:.2f} "
          f"→ recall={best['recall']:.3f}, f1={best['f1']:.3f}")
    print("=" * 70)
    print("\nCheck the MLflow UI at http://localhost:5000 "
          f"→ experiment '{EXPERIMENT}' to compare side by side.")


if __name__ == "__main__":
    main()