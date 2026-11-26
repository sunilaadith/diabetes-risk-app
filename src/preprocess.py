# src/preprocess.py
"""
Preprocessing for the Pima Indians Diabetes dataset.

Responsibilities:
  - Load the raw CSV (no header).
  - Replace physiologically-invalid zeros with NaN.
  - Provide a reusable sklearn Pipeline for imputation + scaling.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

FEATURES_ORDER = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
]

# Column names for the raw CSV (which has no header row).
COLUMNS = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome',
]

# In these columns, 0 is physiologically impossible → treat as missing.
INVALID_ZERO_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']


def load_and_clean(path: str = 'data/pima-indians-diabetes.csv') -> pd.DataFrame:
    """Load the dataset and replace invalid zeros with NaN."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df[INVALID_ZERO_COLS] = df[INVALID_ZERO_COLS].replace(0, np.nan)
    return df


def build_preprocessor() -> Pipeline:
    """Return an unfitted sklearn Pipeline: median impute → standard scale."""
    return Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

def clean_invalid_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically-invalid zeros with NaN (same rule as training).

    At training time `load_and_clean` does this on the CSV. At inference
    time the app must do the *identical* transformation, otherwise the
    model sees inputs it never saw during training.
    """
    df = df.copy()
    df[INVALID_ZERO_COLS] = df[INVALID_ZERO_COLS].replace(0, np.nan)
    return df


# ---- Self-test: run `python src/preprocess.py` to verify ----
if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    df = load_and_clean()
    X = df.drop(columns='Outcome')
    y = df['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    pre = build_preprocessor()

    # NOTE: fit on TRAIN only, then transform test. This is the whole point.
    X_train_s = pre.fit_transform(X_train)
    X_test_s = pre.transform(X_test)

    print("Train shape:", X_train_s.shape)
    print("Test  shape:", X_test_s.shape)
    print("NaNs in train after preprocessing:", int(np.isnan(X_train_s).sum()))
    print("NaNs in test  after preprocessing:", int(np.isnan(X_test_s).sum()))
    print("Per-feature mean (should be ~0):")
    print(np.round(X_train_s.mean(axis=0), 2))
    print("Per-feature std  (should be ~1):")
    print(np.round(X_train_s.std(axis=0), 2))