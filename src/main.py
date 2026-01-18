"""
Fraud Detection Pipeline
========================

Run the full fraud detection pipeline:
    python src/main.py

Requirements:
    - Python 3.10 or 3.11
    - Dataset in data/ folder (from Kaggle)
"""

import os
import sys
import yaml
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import run_preprocessing
from train import run_training, save_models
from evaluate import run_evaluation


def load_config(config_path='config/config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    print("=" * 60)
    print("FRAUD DETECTION PIPELINE")
    print("=" * 60)

    # Load config
    config = load_config()

    # Check data exists
    if not os.path.exists(config['data']['transaction_file']):
        print(f"\nERROR: Data not found at {config['data']['transaction_file']}")
        print("Please download from: https://www.kaggle.com/c/ieee-fraud-detection/data")
        print("Extract to data/ folder")
        return

    # Phase 1: Preprocessing
    print("\n" + "=" * 60)
    print("PHASE 1: PREPROCESSING")
    print("=" * 60)
    X_train, X_test, y_train, y_test = run_preprocessing(config)

    # Phase 2: Training
    print("\n" + "=" * 60)
    print("PHASE 2: TRAINING")
    print("=" * 60)
    base_models, meta_learner, features = run_training(X_train, y_train, config)

    # Save models
    save_models(base_models, meta_learner, features, 'results')

    # Phase 3: Evaluation
    print("\n" + "=" * 60)
    print("PHASE 3: EVALUATION")
    print("=" * 60)
    metrics = run_evaluation(
        base_models, meta_learner,
        X_test, y_test, features,
        config, 'results'
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("\nOutput files in results/:")
    print("  - metrics.json")
    print("  - evaluation_plots.png")
    print("  - shap_summary.png")
    print("  - feature_importance.csv")
    print("  - *_model.joblib (trained models)")


if __name__ == '__main__':
    main()
