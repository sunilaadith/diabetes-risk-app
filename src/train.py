# src/train.py
"""
Train Logistic Regression and Decision Tree on the Pima diabetes data,
compare on Accuracy / Precision / Recall / F1 / ROC-AUC, and report.

This script ONLY trains and reports. Saving the winning model and
MLflow tracking come in the next steps.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

from src.preprocess import load_and_clean, build_preprocessor


def build_full_pipeline(classifier) -> Pipeline:
    """Preprocessing + classifier as a single estimator."""
    return Pipeline(steps=[
        ('preprocessor', build_preprocessor()),
        ('classifier', classifier),
    ])


def main():
    # ---- 1. Load & split ----
    df = load_and_clean()
    X = df.drop(columns='Outcome')
    y = df['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    # ---- 2. Candidate models ----
    # Logistic Regression: linear, well-calibrated probabilities.
    # Decision Tree: non-linear, but prone to overfitting → cap max_depth.
    candidates = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42,
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=5, random_state=42,
        ),
    }

    # ---- 3. Holdout evaluation ----
    holdout_results = {}
    fitted = {}

    for name, clf in candidates.items():
        pipe = build_full_pipeline(clf)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        holdout_results[name] = {
            'Accuracy':  accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall':    recall_score(y_test, y_pred),
            'F1':        f1_score(y_test, y_pred),
            'ROC-AUC':   roc_auc_score(y_test, y_prob),
        }
        fitted[name] = pipe

    # ---- 4. 5-fold cross-validation on TRAIN only (robustness check) ----
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    for name, clf in candidates.items():
        pipe = build_full_pipeline(clf)
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
        )
        cv_results[name] = {
            metric: (scores[f'test_{metric}'].mean(), scores[f'test_{metric}'].std())
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        }

    # ---- 5. Print report ----
    holdout_df = pd.DataFrame(holdout_results).T.round(3)
    print("\n" + "=" * 70)
    print("HOLDOUT TEST METRICS (single 80/20 split, n_test = %d)" % len(y_test))
    print("=" * 70)
    print(holdout_df.to_string())

    print("\n" + "=" * 70)
    print("5-FOLD CV ON TRAINING SET (mean ± std across folds)")
    print("=" * 70)
    for name, metrics in cv_results.items():
        print(f"\n{name}:")
        for m, (mu, sd) in metrics.items():
            print(f"  {m:10s}: {mu:.3f} ± {sd:.3f}")

    # ---- 6. Confusion matrices (so you can see TP/FP/FN/TN) ----
    print("\n" + "=" * 70)
    print("CONFUSION MATRICES (holdout) — rows=true, cols=pred")
    print("=" * 70)
    for name, pipe in fitted.items():
        cm = confusion_matrix(y_test, pipe.predict(X_test))
        print(f"\n{name}:\n{cm}")

    return fitted, holdout_results, cv_results


if __name__ == "__main__":
    main()