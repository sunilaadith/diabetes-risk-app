# Diabetes Risk Estimator

End-to-end MLOps demo on the Pima Indians Diabetes dataset: train, evaluate,
version, deploy, and monitor a diabetes risk classifier.

> ⚠️ **This is a risk estimate from a statistical model, not a medical diagnosis.
At the deployed screening threshold (0.30), the model achieves a recall of ~0.80,
meaning it catches about 80% of true positive cases (and misses 20%).
Outputs are for educational and demonstration purposes only and must not be used for clinical decisions.

---

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Pima CSV    │────▶│  src/mlflow_train│────▶│  MLflow Model       │
│  (768 rows)  │     │  (Pipeline + CV) │     │  Registry (champion)│
└──────────────┘     └──────────────────┘     └──────────┬──────────┘
                                                          │
                                                          ▼
                        ┌──────────────────┐     ┌──────────────────────┐
                        │  SQLite          │◀────│  Streamlit app       │
                        │  predictions.db  │     │  (Docker :8501)      │
                        └──────────────────┘     └──────────┬───────────┘
                                                             │
                                                             ▼
                                                ┌───────────────────────┐
                                                │  MLflow inference     │
                                                │  experiment (per pred)│
                                                └───────────────────────┘
```

**Data flow:** training writes to the registry → the app reads the champion
version from the registry → every prediction is logged to both SQLite
(audit trail) and MLflow (monitoring).

---

## Stack

| Layer | Tool |
| :--- | :--- |
| Data | pandas, numpy |
| Modeling | scikit-learn (LogisticRegression, DecisionTreeClassifier) |
| Experiment tracking | MLflow (Tracking + Model Registry) |
| App | Streamlit |
| Persistence | SQLite |
| Packaging | Docker |
| Testing | pytest |

---

## Project structure

```
.
├── app/
│   └── app.py                 # Streamlit UI
├── src/
│   ├── preprocess.py          # feature cleaning, imputation, scaling
│   ├── eda.py                 # exploratory data analysis
│   ├── train.py               # basic train/eval comparison
│   ├── save_model.py          # (legacy) local .pkl save
│   ├── mlflow_train.py        # MLflow-tracked training + registry
│   └── db.py                  # SQLite persistence
├── tests/
│   ├── conftest.py
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_db.py
├── data/
│   ├── pima-indians-diabetes.csv
│   └── predictions.db         # created at runtime
├── models/                    # (legacy) local pkl + meta
├── mlflow.db                  # MLflow backend store (SQLite)
├── mlruns/                    # MLflow artifacts
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
└── pytest.ini
```

---

## Quickstart

### 1. Install (native)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Train + register the model

```bash
python -m src.mlflow_train
```

This logs **two** runs (Logistic Regression, Decision Tree) and registers
the winner under the alias `diabetes-risk-model@champion`.

### 3. Inspect experiments (optional)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# → http://localhost:5000
```

### 4. Run the app (native)

```bash
streamlit run app/app.py
# → http://localhost:8501
```

### 5. Run the app (Docker)

```bash
docker build -t diabetes-risk-app:0.3.0 .
docker run --rm -p 8501:8501 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/mlflow.db:/app/mlflow.db" \
  -v "$(pwd)/mlruns:$(pwd)/mlruns" \
  diabetes-risk-app:0.3.0
```

### 6. Run the tests

```bash
pytest -v
```

---

## Model selection

Two candidates were trained and evaluated with 5-fold stratified
cross-validation. The **Logistic Regression** was chosen over the Decision
Tree based on:

1. **Higher cross-validated recall** (0.575 vs 0.560, on the recall-
   prioritized metric for a screening tool).
2. **Stability across folds** — recall std 0.023 vs 0.084.
3. **Higher ROC-AUC** on both holdout (0.813 vs 0.762) and CV
   (0.843 vs 0.771).
4. **Calibrated probabilities** — important for the app's displayed
   probability.

The Decision Tree's higher recall on a single holdout split was judged to
be a lucky draw, not corroborated by 5-fold CV.

---

## Threshold Optimization

The default classification threshold (0.5) yielded a recall of 0.575, meaning the model 
missed ~42% of positive cases. For a **screening** application, this is unacceptable — 
the cost of a false negative (missing a sick patient) is much higher than a false positive 
(an unnecessary follow-up test).

To optimize for this use case, we ran an MLflow-tracked threshold sweep (`src/threshold_sweep.py`). 
By moving the decision threshold from **0.50 to 0.30**, we improved the model's operating 
characteristics without any retraining:

| Threshold | Recall | Precision | F1 | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| 0.50 (Default) | 0.500 | 0.600 | 0.545 | 0.708 |
| **0.30 (Deployed)** | **0.796** | **0.597** | **0.683** | **0.740** |

Moving to 0.30 increased recall by ~60% relative (catching 30 more patients out of 100) 
while actually *improving* accuracy and F1. The precision trade-off was minimal. 
Lower thresholds (e.g., 0.20) push recall higher but lead to diminishing F1 returns 
and too many false alarms. The full trade-off curve is logged in the 
`diabetes-threshold` MLflow experiment.

---

## Known limitations

- **Recall ~0.58** — the model misses ~40% of positive cases. A real
  screening tool would need threshold tuning, class weighting, or a more
  expressive model.
- **MLflow artifact URIs are absolute** — they were recorded at training
  time as `file://<host-path>/mlruns/...`. The Docker run command therefore
  mounts `mlruns/` at the same absolute host path. A future refactor
  would use a relative `artifact_location` at experiment creation.
- **Not calibrated for clinical use** — probabilities are well-calibrated
  for the training population, not for the patient in front of you.
  Risk bands (30%, 60%) are UX thresholds, not clinical cutoffs.

---

## What this project demonstrates

- End-to-end ML lifecycle: data → model → deployment → monitoring
- MLflow experiment tracking + model registry with versioned pipelines
- Reproducible containerized deployment with persistent state
- Prediction audit trail + inference monitoring loop
- Contract-level testing of preprocessing, model loading, and DB schema