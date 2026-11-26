# src/save_model.py
"""
Retrain the chosen model, save the full pipeline + metadata to models/.
"""
import json
import joblib
import sklearn
from datetime import datetime, timezone
from pathlib import Path

from src.train import main as train_main


# ---- Selection rationale (see analysis in project notes) ----
# CV favors LogReg on accuracy, precision, F1, ROC-AUC; recall tied within noise.
# LogReg is far more stable across folds; wins ROC-AUC on both holdout and CV.
# Calibrated probabilities matter for the app's probability display.
CHOSEN_MODEL = 'Logistic Regression'
DECISION_THRESHOLD = 0.5
MODELS_DIR = Path('models')


def main():
    # Reuse the training logic from train.py
    fitted, holdout, cv = train_main()

    pipeline = fitted[CHOSEN_MODEL]
    MODELS_DIR.mkdir(exist_ok=True)

    # 1. Save the full pipeline (preprocessing + classifier)
    model_path = MODELS_DIR / 'best_model_pipeline.pkl'
    joblib.dump(pipeline, model_path)

    # 2. Save metadata so the artifact is self-describing
    preprocessor = pipeline.named_steps['preprocessor']
    classifier = pipeline.named_steps['classifier']

    meta = {
        'model_name': CHOSEN_MODEL,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'sklearn_version': sklearn.__version__,
        'decision_threshold': DECISION_THRESHOLD,
        'feature_names': list(
            pipeline.feature_names_in_
        ) if hasattr(pipeline, 'feature_names_in_') else None,
        'holdout_metrics': {k: round(float(v), 4)
                            for k, v in holdout[CHOSEN_MODEL].items()},
        'cv_metrics': {k: {'mean': round(float(m), 4),
                           'std': round(float(s), 4)}
                       for k, (m, s) in cv[CHOSEN_MODEL].items()},
        'classifier_params': classifier.get_params(),
        'preprocessor_params': {
            'imputer_strategy': preprocessor.named_steps['imputer'].strategy,
            'scaler': type(preprocessor.named_steps['scaler']).__name__,
        },
        'limitations': (
            'Recall ~0.56: model misses ~44% of positive cases. '
            'Output is a risk estimate, not a medical diagnosis.'
        ),
    }
    meta_path = MODELS_DIR / 'model_meta.json'
    meta_path.write_text(json.dumps(meta, indent=2))

    print('\n' + '=' * 70)
    print('SAVED ARTIFACTS')
    print('=' * 70)
    print(f'  {model_path}  ({model_path.stat().st_size / 1024:.1f} KB)')
    print(f'  {meta_path}')
    print(f'\n  Model: {CHOSEN_MODEL}')
    print(f'  CV Recall: {meta["cv_metrics"]["recall"]["mean"]:.3f} '
          f'± {meta["cv_metrics"]["recall"]["std"]:.3f}')
    print(f'  CV ROC-AUC: {meta["cv_metrics"]["roc_auc"]["mean"]:.3f} '
          f'± {meta["cv_metrics"]["roc_auc"]["std"]:.3f}')

    return pipeline


if __name__ == '__main__':
    main()