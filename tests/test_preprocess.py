# tests/test_preprocess.py
"""Preprocessing must faithfully encode domain rules; test the rules."""
import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    INVALID_ZERO_COLS, clean_invalid_zeros, load_and_clean, build_preprocessor,
)


def test_load_and_clean_shape():
    df = load_and_clean()
    assert df.shape == (768, 9)
    assert 'Outcome' in df.columns


def test_invalid_zeros_replaced_with_nan():
    """Every 0 in INVALID_ZERO_COLS must become NaN; other columns keep their 0s."""
    df = load_and_clean()
    for col in INVALID_ZERO_COLS:
        # No zero should remain
        assert (df[col] == 0).sum() == 0, f"{col} still has zeros"
        # And no negative values snuck in
        assert (df[col] < 0).sum() == 0, f"{col} has negatives"


def test_clean_invalid_zeros_is_idempotent(valid_patient):
    """Calling clean twice == calling once (no side effects)."""
    raw = pd.DataFrame([valid_patient])
    once = clean_invalid_zeros(raw)
    twice = clean_invalid_zeros(once)
    pd.testing.assert_frame_equal(once, twice)


def test_clean_invalid_zeros_only_touches_invalid_columns():
    """Pregnancies=0 is legitimate (never had a pregnancy) — must survive."""
    row = pd.DataFrame([{
        'Pregnancies': 0, 'Glucose': 0, 'BloodPressure': 70,
        'SkinThickness': 20, 'Insulin': 80, 'BMI': 30.0,
        'DiabetesPedigreeFunction': 0.5, 'Age': 30,
    }])
    out = clean_invalid_zeros(row)
    assert out['Pregnancies'].iloc[0] == 0        # preserved
    assert pd.isna(out['Glucose'].iloc[0])         # imputed later


def test_preprocessor_output_has_no_nans(high_risk_patient):
    """End-to-end: raw with zeros → imputed+scaled → no NaNs, correct shape."""
    raw = pd.DataFrame([high_risk_patient])
    raw['Glucose'] = 0    # inject a missing value

    pipe = build_preprocessor()
    # Fit on realistic data so medians/scales are meaningful
    df = load_and_clean()
    X_train = df.drop(columns='Outcome').astype(float)
    pipe.fit(X_train)

    out = pipe.transform(clean_invalid_zeros(raw))
    assert out.shape == (1, 8)
    assert not np.isnan(out).any()