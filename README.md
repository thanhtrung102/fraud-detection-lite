# Fraud Detection with Stacking Ensemble

A lightweight, memory-efficient fraud detection system using XGBoost, LightGBM, and CatBoost stacking ensemble.

## Quick Start

```bash
# 1. Setup environment (Python 3.10 or 3.11)
py -3.11 -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from Kaggle
# https://www.kaggle.com/c/ieee-fraud-detection/data
# Extract to data/ folder

# 4. Run the pipeline
python src/main.py
```

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 94.4% |
| AUC-ROC | 94.3% |
| Recall | 78.0% |

## Project Structure

```
fraud-detection-lite/
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml
├── data/                  # Place Kaggle data here
│   ├── train_transaction.csv
│   └── train_identity.csv
├── src/
│   ├── main.py           # Run full pipeline
│   ├── preprocess.py     # Data preprocessing
│   ├── train.py          # Model training
│   └── evaluate.py       # Evaluation & plots
└── results/              # Output files
```

## Pipeline Overview

1. **Preprocess**: Load data, impute missing values, encode categoricals, balance classes
2. **Feature Selection**: SHAP-based top 30 features
3. **Train**: XGBoost + LightGBM + CatBoost stacking ensemble
4. **Evaluate**: Metrics, confusion matrix, ROC curve, SHAP plots

## Requirements

- Python 3.10 or 3.11 (CatBoost not available for 3.13+)
- 16GB RAM recommended
- ~2GB disk for dataset

## Dataset

Download from [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data):
- `train_transaction.csv` (590K transactions)
- `train_identity.csv` (144K identity records)

## License

MIT
