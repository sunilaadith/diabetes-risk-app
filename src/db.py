# src/db.py
"""
SQLite persistence for prediction logs.

Schema stores:
  - WHO predicted (model_name, model_version)
  - WHAT was asked (raw inputs + which features were imputed)
  - WHAT was answered (probability, risk band, binary prediction)

Design notes:
  - One connection per call (thread-safe with Streamlit's reruns).
  - WAL mode: readers don't block the writer.
  - Imputed columns stored as a JSON string (SQLite has no list type).
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / 'data' / 'predictions.db'

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_utc   TEXT    NOT NULL,
    model_name       TEXT    NOT NULL,
    model_version    TEXT    NOT NULL,
    pregnancies      REAL,
    glucose          REAL,
    blood_pressure   REAL,
    skin_thickness   REAL,
    insulin          REAL,
    bmi              REAL,
    dpf              REAL,
    age              REAL,
    imputed_columns  TEXT,
    probability      REAL    NOT NULL,
    risk_band        TEXT    NOT NULL,
    prediction       INTEGER NOT NULL
);
"""


@contextmanager
def _connect():
    """Short-lived connection; ensures schema exists; commits on success."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute('PRAGMA journal_mode=WAL;')
        conn.execute(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_prediction(*, input_dict, imputed_columns, probability, risk_band,
                   prediction, model_name, model_version) -> int:
    """Insert one prediction row. Returns the new row id."""
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                created_at_utc, model_name, model_version,
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, dpf, age,
                imputed_columns, probability, risk_band, prediction
            ) VALUES (?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec='seconds'),
                model_name, model_version,
                input_dict['Pregnancies'], input_dict['Glucose'],
                input_dict['BloodPressure'], input_dict['SkinThickness'],
                input_dict['Insulin'], input_dict['BMI'],
                input_dict['DiabetesPedigreeFunction'], input_dict['Age'],
                json.dumps(imputed_columns),
                float(probability), risk_band, int(prediction),
            ),
        )
        return cur.lastrowid


def get_recent_predictions(limit: int = 20) -> pd.DataFrame:
    """Return recent prediction rows (newest first) as a DataFrame."""
    with _connect() as conn:
        return pd.read_sql_query(
            'SELECT * FROM predictions ORDER BY id DESC LIMIT ?',
            conn, params=(limit,),
        )