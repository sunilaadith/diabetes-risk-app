# tests/test_db.py
"""DB tests use an isolated temp database — never touch the production one."""
import sqlite3
from pathlib import Path

import pytest

import src.db as db_module


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Redirect DB_PATH to a temp file for this test only."""
    temp_path = tmp_path / "test_predictions.db"
    monkeypatch.setattr(db_module, "DB_PATH", temp_path)
    yield temp_path
    # Cleanup: sqlite3 sidecar files
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(temp_path) + suffix)
        if p.exists():
            p.unlink()


def _sample_row(**overrides):
    base = dict(
        input_dict={
            'Pregnancies': 2, 'Glucose': 120, 'BloodPressure': 70,
            'SkinThickness': 20, 'Insulin': 80, 'BMI': 28.0,
            'DiabetesPedigreeFunction': 0.4, 'Age': 35,
        },
        imputed_columns=[],
        probability=0.42,
        risk_band='Moderate',
        prediction=0,
        model_name='diabetes-risk-model',
        model_version='diabetes-risk-model@v3',
    )
    base.update(overrides)
    return base


def test_log_prediction_creates_schema_and_row(temp_db):
    row_id = db_module.log_prediction(**_sample_row())
    assert row_id >= 1
    assert temp_db.exists()

    # Verify the row actually landed with the right values
    conn = sqlite3.connect(temp_db)
    cur = conn.execute(
        "SELECT model_version, probability, risk_band FROM predictions WHERE id=?",
        (row_id,),
    )
    mv, prob, band = cur.fetchone()
    conn.close()
    assert mv == 'diabetes-risk-model@v3'
    assert abs(prob - 0.42) < 1e-9
    assert band == 'Moderate'


def test_get_recent_predictions_newest_first(temp_db):
    ids = [
        db_module.log_prediction(**_sample_row(probability=p))
        for p in (0.1, 0.3, 0.7, 0.9)
    ]
    df = db_module.get_recent_predictions(limit=10)
    assert len(df) == 4
    assert list(df['id']) == list(reversed(ids))  # newest first


def test_imputed_columns_round_trip_as_json(temp_db):
    row_id = db_module.log_prediction(
        **_sample_row(imputed_columns=['Glucose', 'Insulin'])
    )
    conn = sqlite3.connect(temp_db)
    row = conn.execute(
        "SELECT imputed_columns FROM predictions WHERE id=?", (row_id,)
    ).fetchone()
    conn.close()
    # Stored as JSON string
    assert row[0] == '["Glucose", "Insulin"]'