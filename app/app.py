# app/app.py
"""
Streamlit UI for the diabetes risk estimator.

Sources the model from the MLflow Model Registry (champion alias),
logs each prediction to a `diabetes-inference` experiment, and persists
inputs + results to SQLite.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import mlflow
import pandas as pd
import streamlit as st
from mlflow.tracking import MlflowClient

# --- Robust project-root discovery ---
_here = Path(__file__).resolve()
_candidates = [_here.parent.parent, Path.cwd(), Path.cwd().parent]
PROJECT_ROOT = next(
    (c for c in _candidates if (c / 'src' / 'preprocess.py').exists()), None,
)
if PROJECT_ROOT is None:
    raise ImportError(
        "Could not locate 'src/'. Ensure you launch from project root."
    )
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_invalid_zeros  # noqa: E402
from src.db import log_prediction, get_recent_predictions  # noqa: E402


# ---- Config ----
REGISTERED_MODEL = "diabetes-risk-model"
CHAMPION_ALIAS   = "champion"
INFERENCE_EXP    = "diabetes-inference"
MLFLOW_URI       = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

FEATURES = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
]

st.set_page_config(page_title='Diabetes Risk Estimator', page_icon='🩺', layout='wide')


# ---------------- Load model + metadata from the registry ----------------
@st.cache_resource
def load_artifacts():
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient(tracking_uri=MLFLOW_URI)

    try:
        model = mlflow.sklearn.load_model(
            f"models:/{REGISTERED_MODEL}@{CHAMPION_ALIAS}"
        )
        mv = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    except Exception as e:
        st.error(
            f'Could not load model `{REGISTERED_MODEL}@{CHAMPION_ALIAS}` '
            f'from MLflow registry.\n\n'
            f'Tracking URI: `{MLFLOW_URI}`\n\n'
            f'Error: `{e}`\n\n'
            'Make sure you have run `python -m src.mlflow_train` and that '
            '`mlflow.db` exists at the project root.'
        )
        st.stop()

    # Pull CV metrics from the source run of the champion version
    source_run = client.get_run(mv.run_id)
    m = source_run.data.metrics
    cv_metrics = {
        'accuracy':  {'mean': m.get('cv_accuracy', 0.0),  'std': m.get('cv_accuracy_std', 0.0)},
        'precision': {'mean': m.get('cv_precision', 0.0), 'std': m.get('cv_precision_std', 0.0)},
        'recall':    {'mean': m.get('cv_recall', 0.0),    'std': m.get('cv_recall_std', 0.0)},
        'f1':        {'mean': m.get('cv_f1', 0.0),        'std': m.get('cv_f1_std', 0.0)},
        'roc_auc':   {'mean': m.get('cv_roc_auc', 0.0),   'std': m.get('cv_roc_auc_std', 0.0)},
    }

    # Ensure the inference experiment exists
    exp = mlflow.get_experiment_by_name(INFERENCE_EXP)
    inference_exp_id = (
        exp.experiment_id if exp else mlflow.create_experiment(INFERENCE_EXP)
    )

    meta = {
        'registered_model': REGISTERED_MODEL,
        'version': mv.version,
        'alias': CHAMPION_ALIAS,
        'source_run_id': mv.run_id,
        'cv_metrics': cv_metrics,
        'limitations': (
            'Recall ~0.58: model misses ~40% of true positive cases. '
            'Output is a risk estimate, not a medical diagnosis.'
        ),
    }
    return model, meta, inference_exp_id


model, meta, inference_exp_id = load_artifacts()


# ---------------- Header + disclaimer ----------------
st.title('🩺 Diabetes Risk Estimator')
st.warning(
    '⚠️ **This is a risk estimate from a statistical model — not a medical '
    'diagnosis.** The model has a recall of ~0.80 (at the tuned screening '
    'threshold), meaning it misses about 20% of true positive cases. '
    'Always consult a qualified healthcare professional.'
)


# ---------------- Sidebar: model card ----------------
with st.sidebar:
    st.header('Model card')
    st.write(f'**Registered model:** `{meta["registered_model"]}`')
    st.write(f'**Champion version:** `v{meta["version"]}` (`@{meta["alias"]}`)')
    st.write(f'**Source run:** `{meta["source_run_id"][:12]}…`')
    st.divider()
    st.write('**Cross-validated metrics (5-fold)**')
    for metric, stats in meta['cv_metrics'].items():
        st.write(f'- `{metric}`: {stats["mean"]:.3f} ± {stats["std"]:.3f}')
    st.divider()
    st.caption(meta['limitations'])


# ---------------- Input form ----------------
st.subheader('Patient attributes')
col1, col2 = st.columns(2)
with col1:
    pregnancies = st.number_input('Pregnancies', min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input('Glucose (mg/dL)', min_value=0, max_value=250, value=100, step=1)
    blood_pressure = st.number_input('Blood Pressure (mm Hg)', min_value=0, max_value=150, value=70, step=1)
    skin_thickness = st.number_input('Skin Thickness (mm)', min_value=0, max_value=100, value=20, step=1)
with col2:
    insulin = st.number_input('Insulin (μU/mL)', min_value=0, max_value=900, value=80, step=1)
    bmi = st.number_input('BMI', min_value=0.0, max_value=70.0, value=30.0, step=0.1, format='%.1f')
    dpf = st.number_input('Diabetes Pedigree Function', min_value=0.0, max_value=3.0,
                          value=0.5, step=0.01, format='%.2f')
    age = st.number_input('Age (years)', min_value=1, max_value=120, value=30, step=1)

input_dict = {
    'Pregnancies': pregnancies, 'Glucose': glucose,
    'BloodPressure': blood_pressure, 'SkinThickness': skin_thickness,
    'Insulin': insulin, 'BMI': bmi,
    'DiabetesPedigreeFunction': dpf, 'Age': age,
}
raw_df = pd.DataFrame([input_dict])[FEATURES]


# ---------------- Predict ----------------
if st.button('Predict diabetes risk', type='primary'):
    cleaned_df = clean_invalid_zeros(raw_df)
    imputed_cols = [c for c in cleaned_df.columns if cleaned_df[c].isna().any()]
    if imputed_cols:
        st.info(
            f'Values of 0 entered for **{", ".join(imputed_cols)}** are '
            'treated as missing and imputed with the training median.'
        )

    prob = float(model.predict_proba(cleaned_df)[0, 1])
    DECISION_THRESHOLD = 0.30   # tuned via src/threshold_sweep.py for screening use case
    pred = int(prob >= DECISION_THRESHOLD)

    if prob < 0.30:
        band, level = 'Low', 'success'
    elif prob < 0.60:
        band, level = 'Moderate', 'warning'
    else:
        band, level = 'High', 'error'

    st.markdown('---')
    m1, m2 = st.columns(2)
    with m1:
        st.metric('Estimated probability', f'{prob:.1%}')
    with m2:
        st.metric('Risk band', band)
    st.progress(prob)

    message = {
        'success': f'The model estimates a **{band.lower()}** probability of diabetes.',
        'warning': f'The model estimates a **{band.lower()}** probability of diabetes. '
                   'Consider discussing this with a healthcare professional.',
        'error':   f'The model estimates a **{band.lower()}** probability of diabetes. '
                   'Please consult a healthcare professional.',
    }[level]
    getattr(st, level)(message)
    st.caption(f'Binary classification at threshold {DECISION_THRESHOLD:.2f}: '
           f'{"diabetes" if pred == 1 else "no diabetes"}')

    # ----- Persist to SQLite -----
    model_version_str = f'{REGISTERED_MODEL}@v{meta["version"]}'
    try:
        row_id = log_prediction(
            input_dict=input_dict,
            imputed_columns=imputed_cols,
            probability=prob,
            risk_band=band,
            prediction=pred,
            model_name=REGISTERED_MODEL,
            model_version=model_version_str,
        )
        st.caption(f'Prediction logged to SQLite (row id = {row_id}, '
                   f'model = `{model_version_str}`).')
    except Exception as e:
        st.warning(f'SQLite logging failed: {e}')

    # ----- Log inference to MLflow -----
    try:
        with mlflow.start_run(
            experiment_id=inference_exp_id,
            run_name=f"inference-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        ):
            mlflow.log_params({
                'model_version': str(meta['version']),
                'model_alias':   meta['alias'],
                **{f'in_{k}': v for k, v in input_dict.items()},
                'imputed_columns': ','.join(imputed_cols) if imputed_cols else 'none',
            })
            mlflow.log_metrics({
                'probability': prob,
                'prediction':  pred,
            })
            mlflow.set_tags({
                'risk_band': band,
                'source':    'streamlit-app',
            })
        st.caption(f'Inference logged to MLflow experiment `{INFERENCE_EXP}`.')
    except Exception as e:
        st.warning(f'MLflow inference logging failed: {e}')

    # ---------------- Feature contributions ----------------
    with st.expander('Why this prediction? (feature contributions)', expanded=True):
        preprocessor = model.named_steps['preprocessor']
        classifier = model.named_steps['classifier']
        scaled = preprocessor.transform(cleaned_df)[0]
        coefs = classifier.coef_[0]
        contrib_df = pd.DataFrame({
            'feature': FEATURES,
            'contribution': coefs * scaled,
        })
        chart = alt.Chart(contrib_df).mark_bar().encode(
            x=alt.X('contribution:Q', title='Contribution to log-odds'),
            y=alt.Y('feature:N', sort='-x', title=None),
            color=alt.condition(
                alt.datum.contribution > 0,
                alt.value('#d62728'),
                alt.value('#2ca02c'),
            ),
            tooltip=[alt.Tooltip('feature:N'),
                     alt.Tooltip('contribution:Q', format='.3f')],
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption(
            'Positive contributions (red) push toward diabetes; negative '
            '(green) push away. Values are log-odds, not probabilities.'
        )

    st.caption(
        '⚠️ This is a **risk estimate**, not a medical diagnosis. '
        'Risk bands are UX thresholds, not clinically validated cutoffs.'
    )


# ---------------- Recent predictions ----------------
st.markdown('---')
with st.expander('Recent predictions (from SQLite)'):
    recent = get_recent_predictions(limit=10)
    if recent.empty:
        st.info('No predictions logged yet.')
    else:
        recent = recent.copy()
        recent['probability_pct'] = (recent['probability'] * 100).round(1)
        st.dataframe(
            recent[['id', 'created_at_utc', 'probability_pct',
                    'risk_band', 'prediction', 'model_version']],
            hide_index=True, use_container_width=True,
        )
        st.caption(f'Last {len(recent)} predictions, newest first.')