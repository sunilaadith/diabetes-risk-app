# tests/conftest.py
"""Shared fixtures for the test suite."""
import sys
from pathlib import Path

import pytest

# Ensure the project root is importable regardless of where pytest runs from
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import FEATURES_ORDER  # noqa: E402


@pytest.fixture
def valid_patient() -> dict:
    """A row of realistic, valid inputs (no zeros)."""
    return {
        'Pregnancies': 2,
        'Glucose': 120,
        'BloodPressure': 70,
        'SkinThickness': 25,
        'Insulin': 100,
        'BMI': 28.5,
        'DiabetesPedigreeFunction': 0.4,
        'Age': 35,
    }


@pytest.fixture
def high_risk_patient() -> dict:
    return {
        'Pregnancies': 6,
        'Glucose': 180,
        'BloodPressure': 88,
        'SkinThickness': 40,
        'Insulin': 300,
        'BMI': 42.0,
        'DiabetesPedigreeFunction': 1.2,
        'Age': 55,
    }