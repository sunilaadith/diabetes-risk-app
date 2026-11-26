# src/mlflow_train.py
"""
Train both models with MLflow tracking + model registry.

Logs params, holdout metrics, CV metrics (mean + std), and the FULL
sklearn Pipeline (preprocessing + classifier) as a single registered
model artifact. The winning model (highest CV recall) gets the
'champion' alias in the registry, so the app can load it by name:

    models:/diabetes-risk-model@champion

No local .pkl file is needed after this runs.
"""
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocess import build_preprocessor, load_and_clean

# ---- Config ----
EXPERIMENT       = "diabetes-prediction"
REGISTERED_MODEL = "diabetes-risk-model"
CHAMPION_ALIAS   = "champion"

# Model Registry requires a database backend (the plain file: store can't do it).
# Paths are relative to CWD → works on host (project root) and in Docker (/app).
MLFLOW_DB        = Path(os.environ.get("MLFLOW_DB", "mlflow.db")).resolve()
MLFLOW_ARTIFACTS = Path(os.environ.get("MLFLOW_ARTIFACTS", "mlruns")).resolve()


def build_full_pipeline(classifier):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def main():
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
    mlflow.set_experiment(EXPERIMENT)

    df = load_and_clean()
    X  = df.drop(columns="Outcome")
    y  = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    candidates = {
        "logistic-regression": LogisticRegression(max_iter=1000, random_state=42),
        "decision-tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best = {"cv_recall": -1.0, "run_id": None, "version": None, "name": None}

    for name, clf in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            pipe = build_full_pipeline(clf)
            pipe.fit(X_train, y_train)

            # Holdout metrics
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            holdout = {
                "holdout_accuracy":  accuracy_score(y_test, y_pred),
                "holdout_precision": precision_score(y_test, y_pred),
                "holdout_recall":    recall_score(y_test, y_pred),
                "holdout_f1":        f1_score(y_test, y_pred),
                "holdout_roc_auc":   roc_auc_score(y_test, y_prob),
            }

            # CV metrics (mean + std)
            cv_out = cross_validate(
                pipe, X_train, y_train, cv=cv,
                scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            )
            cv_mean = {f"cv_{m}": float(cv_out[f"test_{m}"].mean())
                       for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
            cv_std  = {f"cv_{m}_std": float(cv_out[f"test_{m}"].std())
                       for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}

            # Log params + metrics
            mlflow.log_params({
                "model_type": name,
                **{f"clf__{k}": str(v) for k, v in clf.get_params().items()},
            })
            mlflow.log_metrics({**holdout, **cv_mean, **cv_std})

                        # Log the FULL pipeline AND register it in the model registry.
            # Cast to float so the signature accepts NaN/float inputs at inference time
            # (the app cleans invalid zeros to NaN, which forces float columns).
            X_train_float = X_train.astype(float)
            signature = infer_signature(X_train_float, pipe.predict(X_train_float))
            info = mlflow.sklearn.log_model(
                sk_model=pipe,
                artifact_path="model",
                signature=signature,
                input_example=X_train_float.head(3),
                registered_model_name=REGISTERED_MODEL,
            )
            print(f"[{name:20s}]  holdout_recall={holdout['holdout_recall']:.3f}  "
                  f"cv_recall={cv_mean['cv_recall']:.3f}  "
                  f"version={info.registered_model_version}")

            # Track the winner by CV recall (our selection criterion)
            if cv_mean["cv_recall"] > best["cv_recall"]:
                best.update({
                    "cv_recall": cv_mean["cv_recall"],
                    "run_id":    run.info.run_id,
                    "version":   info.registered_model_version,
                    "name":      name,
                })

    # Point the 'champion' alias at the winning version
    if best["version"] is not None:
        client = MlflowClient()
        client.set_registered_model_alias(
            name=REGISTERED_MODEL,
            alias=CHAMPION_ALIAS,
            version=best["version"],
        )
        print("\n" + "=" * 65)
        print(f"  CHAMPION : {best['name']}")
        print(f"  version  : {best['version']}")
        print(f"  cv_recall: {best['cv_recall']:.3f}")
        print(f"  alias    : @{CHAMPION_ALIAS}")
        print(f"  run_id   : {best['run_id']}")
        print("=" * 65)


if __name__ == "__main__":
    main()