"""Model training module for fraud detection."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import shap
import joblib


def select_features_shap(X_train, y_train, n_features=30, sample_size=50000):
    """Select top features using SHAP importance."""
    print(f"\nSelecting top {n_features} features using SHAP...")

    # Sample for efficiency
    if len(X_train) > sample_size:
        idx = np.random.choice(len(X_train), size=sample_size, replace=False)
        X_sample = X_train.iloc[idx]
        y_sample = y_train.iloc[idx]
    else:
        X_sample, y_sample = X_train, y_train

    # Train quick model
    model = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        random_state=42, n_jobs=-1, verbosity=0
    )
    model.fit(X_sample, y_sample)

    # Compute SHAP
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample.iloc[:5000])

    # Get top features
    importance = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(importance)[-n_features:]
    top_features = [X_train.columns[i] for i in top_idx]

    print(f"Top 5 features: {top_features[-5:]}")
    return top_features


def train_base_models(X_train, y_train, config):
    """Train XGBoost, LightGBM, and CatBoost base models."""
    models = {}

    print("\nTraining XGBoost...")
    models['xgboost'] = XGBClassifier(
        n_estimators=config['models']['xgboost']['n_estimators'],
        max_depth=config['models']['xgboost']['max_depth'],
        learning_rate=config['models']['xgboost']['learning_rate'],
        random_state=42, n_jobs=-1, verbosity=0
    )
    models['xgboost'].fit(X_train, y_train)

    print("Training LightGBM...")
    models['lightgbm'] = LGBMClassifier(
        n_estimators=config['models']['lightgbm']['n_estimators'],
        max_depth=config['models']['lightgbm']['max_depth'],
        learning_rate=config['models']['lightgbm']['learning_rate'],
        random_state=42, verbose=-1, n_jobs=-1
    )
    models['lightgbm'].fit(X_train, y_train)

    print("Training CatBoost...")
    models['catboost'] = CatBoostClassifier(
        iterations=config['models']['catboost']['iterations'],
        depth=config['models']['catboost']['depth'],
        learning_rate=config['models']['catboost']['learning_rate'],
        random_seed=42, verbose=0
    )
    models['catboost'].fit(X_train, y_train)

    return models


def train_meta_learner(base_models, X_train, y_train, config):
    """Train meta-learner on base model predictions."""
    print("Training meta-learner...")

    # Get base predictions
    preds = []
    for name, model in base_models.items():
        preds.append(model.predict_proba(X_train)[:, 1])

    meta_features = np.column_stack(preds)

    meta_learner = XGBClassifier(
        n_estimators=config['models']['meta_learner']['n_estimators'],
        max_depth=config['models']['meta_learner']['max_depth'],
        learning_rate=config['models']['meta_learner']['learning_rate'],
        random_state=42, verbosity=0
    )
    meta_learner.fit(meta_features, y_train)

    return meta_learner


def predict_stacking(base_models, meta_learner, X):
    """Generate predictions from stacking ensemble."""
    preds = []
    for name, model in base_models.items():
        preds.append(model.predict_proba(X)[:, 1])

    meta_features = np.column_stack(preds)
    return meta_learner.predict_proba(meta_features)[:, 1]


def save_models(base_models, meta_learner, features, output_dir):
    """Save trained models and feature list."""
    print(f"\nSaving models to {output_dir}/")
    for name, model in base_models.items():
        joblib.dump(model, f"{output_dir}/{name}_model.joblib")

    joblib.dump(meta_learner, f"{output_dir}/meta_learner.joblib")

    with open(f"{output_dir}/features.txt", 'w') as f:
        f.write('\n'.join(features))


def run_training(X_train, y_train, config):
    """Run full training pipeline."""
    # Feature selection
    features = select_features_shap(
        X_train, y_train,
        n_features=config['feature_selection']['n_features'],
        sample_size=config['feature_selection']['shap_sample_size']
    )

    # Filter to selected features
    X_train_sel = X_train[features].astype(np.float32)

    # Train base models
    base_models = train_base_models(X_train_sel, y_train, config)

    # Train meta-learner
    meta_learner = train_meta_learner(base_models, X_train_sel, y_train, config)

    return base_models, meta_learner, features
