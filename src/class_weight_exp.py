# src/class_weight_exp.py
"""
Retrain LogReg with class_weight='balanced' — trades precision for recall.
Also tests add_indicator=True on the imputer (captures 'was missing' signal,
which for Insulin at 48% missing could matter).
"""
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import load_and_clean

MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT = "diabetes-recall-improvement"


def make_pipeline(clf, add_indicator: bool) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])


def main():
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT)
    mlflow.set_experiment(EXPERIMENT)

    df = load_and_clean()
    X = df.drop(columns="Outcome").astype(float)
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    variants = {
        "baseline":                     (LogisticRegression(max_iter=1000, random_state=42), False),
        "class_weight_balanced":        (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), False),
        "add_indicator":                (LogisticRegression(max_iter=1000, random_state=42), True),
        "balanced+add_indicator":       (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), True),
    }

    print(f"\n{'variant':<28}  {'acc':>6}  {'prec':>6}  {'rec':>6}  {'f1':>6}  {'auc':>6}")
    print("-" * 68)

    best = {"recall": 0.0, "name": None, "pipeline": None}

    for name, (clf, add_ind) in variants.items():
        with mlflow.start_run(run_name=name):
            pipe = make_pipeline(clf, add_ind)
            pipe.fit(X_train, y_train)

            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            holdout = {
                "holdout_accuracy":  accuracy_score(y_test, y_pred),
                "holdout_precision": precision_score(y_test, y_pred),
                "holdout_recall":    recall_score(y_test, y_pred),
                "holdout_f1":        f1_score(y_test, y_pred),
                "holdout_roc_auc":   roc_auc_score(y_test, y_prob),
            }
            cv_out = cross_validate(
                pipe, X_train, y_train, cv=cv,
                scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            )
            cv_mean = {f"cv_{m}": float(cv_out[f"test_{m}"].mean())
                       for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
            cv_std  = {f"cv_{m}_std": float(cv_out[f"test_{m}"].std())
                       for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}

            mlflow.log_params({
                "variant": name,
                "class_weight": str(clf.class_weight),
                "add_indicator": add_ind,
            })
            mlflow.log_metrics({**holdout, **cv_mean, **cv_std})

            sig = infer_signature(X_train, pipe.predict(X_train))
            mlflow.sklearn.log_model(
                sk_model=pipe, artifact_path="model", signature=sig,
                input_example=X_train.head(3),
            )

            print(f"{name:<28}  {holdout['holdout_accuracy']:>6.3f}  "
                  f"{holdout['holdout_precision']:>6.3f}  "
                  f"{holdout['holdout_recall']:>6.3f}  "
                  f"{holdout['holdout_f1']:>6.3f}  "
                  f"{holdout['holdout_roc_auc']:>6.3f}")

            if cv_mean["cv_recall"] > best["recall"]:
                best.update({"recall": cv_mean["cv_recall"],
                             "name": name, "pipeline": pipe})

    print("\n" + "=" * 68)
    print(f"Best CV recall: {best['name']} (cv_recall={best['recall']:.3f})")
    print("=" * 68)
    print("\nIf this beats the current champion, promote it via the UI")
    print("or use MlflowClient().set_registered_model_alias(...).")


if __name__ == "__main__":
    main()