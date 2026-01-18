"""Data preprocessing module for fraud detection."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import RandomOverSampler
import gc


def reduce_memory(df):
    """Reduce DataFrame memory usage by downcasting numeric types."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
    return df


def load_data(transaction_path, identity_path):
    """Load and merge transaction and identity data."""
    print("Loading transaction data...")
    train_txn = pd.read_csv(transaction_path)
    train_txn = reduce_memory(train_txn)

    print("Loading identity data...")
    train_id = pd.read_csv(identity_path)
    train_id = reduce_memory(train_id)

    print("Merging datasets...")
    df = train_txn.merge(train_id, on='TransactionID', how='left')
    del train_txn, train_id
    gc.collect()

    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def preprocess(df):
    """Preprocess data: handle missing values, encode categoricals."""
    # Separate target
    y = df['isFraud'].copy()
    X = df.drop(['isFraud', 'TransactionID'], axis=1)

    # Identify column types
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    print(f"Numerical: {len(numerical_cols)}, Categorical: {len(categorical_cols)}")

    # Impute missing values
    print("Imputing missing values...")
    for col in numerical_cols:
        X[col] = X[col].fillna(X[col].median())

    # Encode categoricals
    print("Encoding categorical variables...")
    le = LabelEncoder()
    for col in categorical_cols:
        X[col] = X[col].fillna('missing')
        X[col] = le.fit_transform(X[col].astype(str))

    return X, y


def split_and_balance(X, y, test_size=0.2, random_state=42):
    """Split data and balance training set."""
    print(f"Splitting data ({int((1-test_size)*100)}/{int(test_size*100)})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")
    print(f"Fraud rate: {y_train.mean()*100:.2f}%")

    # Balance training data
    print("Balancing training data...")
    ros = RandomOverSampler(random_state=random_state)
    X_train_bal, y_train_bal = ros.fit_resample(X_train, y_train)

    print(f"After balancing: {len(X_train_bal):,} samples")

    return X_train_bal, X_test, y_train_bal, y_test


def run_preprocessing(config):
    """Run full preprocessing pipeline."""
    # Load data
    df = load_data(
        config['data']['transaction_file'],
        config['data']['identity_file']
    )

    # Preprocess
    X, y = preprocess(df)
    del df
    gc.collect()

    # Split and balance
    X_train, X_test, y_train, y_test = split_and_balance(
        X, y,
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state']
    )

    return X_train, X_test, y_train, y_test
