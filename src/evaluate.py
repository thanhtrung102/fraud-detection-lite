"""Evaluation module for fraud detection."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import json


def find_optimal_threshold(y_true, y_proba, start=0.3, end=0.7, step=0.01):
    """Find threshold that maximizes F1 score."""
    best_f1, best_thresh = 0, 0.5

    for thresh in np.arange(start, end, step):
        y_pred = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    return best_thresh, best_f1


def compute_metrics(y_true, y_pred, y_proba):
    """Compute classification metrics."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'auc_roc': roc_auc_score(y_true, y_proba),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }


def print_results(metrics, threshold):
    """Print formatted results."""
    print("\n" + "=" * 50)
    print("CLASSIFICATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"AUC-ROC:   {metrics['auc_roc']:.4f}")
    print(f"Threshold: {threshold:.2f}")

    cm = np.array(metrics['confusion_matrix'])
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"                Legit    Fraud")
    print(f"Actual Legit  {cm[0,0]:7,}  {cm[0,1]:7,}")
    print(f"Actual Fraud  {cm[1,0]:7,}  {cm[1,1]:7,}")
    print("=" * 50)


def plot_results(y_true, y_pred, y_proba, output_dir):
    """Generate and save evaluation plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt=',', cmap='Blues', ax=axes[1],
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_title('Confusion Matrix')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/evaluation_plots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_dir}/evaluation_plots.png")


def plot_shap(model, X_test, features, output_dir, n_samples=1000):
    """Generate SHAP summary plot."""
    print("Generating SHAP plots...")

    # Sample for efficiency
    idx = np.random.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)
    X_sample = X_test.iloc[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Summary plot
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=30)
    plt.title('SHAP Feature Importance')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_dir}/shap_summary.png")

    # Save feature importance
    importance = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': features,
        'importance': importance
    }).sort_values('importance', ascending=False)
    importance_df.to_csv(f'{output_dir}/feature_importance.csv', index=False)


def save_metrics(metrics, threshold, output_dir):
    """Save metrics to JSON."""
    metrics['optimal_threshold'] = threshold
    with open(f'{output_dir}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {output_dir}/metrics.json")


def run_evaluation(base_models, meta_learner, X_test, y_test, features, config, output_dir):
    """Run full evaluation pipeline."""
    from train import predict_stacking

    # Filter features
    X_test_sel = X_test[features].astype(np.float32)

    # Predict
    print("\nGenerating predictions...")
    y_proba = predict_stacking(base_models, meta_learner, X_test_sel)

    # Find optimal threshold
    threshold, _ = find_optimal_threshold(
        y_test, y_proba,
        start=config['threshold']['search_start'],
        end=config['threshold']['search_end'],
        step=config['threshold']['search_step']
    )
    y_pred = (y_proba >= threshold).astype(int)

    # Compute metrics
    metrics = compute_metrics(y_test, y_pred, y_proba)

    # Print results
    print_results(metrics, threshold)

    # Save outputs
    plot_results(y_test, y_pred, y_proba, output_dir)
    plot_shap(base_models['xgboost'], X_test_sel, features, output_dir)
    save_metrics(metrics, threshold, output_dir)

    return metrics
