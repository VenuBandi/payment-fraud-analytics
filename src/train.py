"""Train XGBoost + LightGBM fraud detection models with temporal split."""
import mlflow
import mlflow.xgboost
import mlflow.lightgbm
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, classification_report)
from sklearn.preprocessing import StandardScaler
from data_loader import load_data, temporal_split

mlflow.set_experiment("payment-fraud-detection")

SCALE_COLS = ["Amount", "Time"]


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    scaler = StandardScaler()
    df[SCALE_COLS] = scaler.fit_transform(df[SCALE_COLS])
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def evaluate(model, X_test, y_test, name: str):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc":           roc_auc_score(y_test, proba),
        "avg_precision":     average_precision_score(y_test, proba),
        "f1":                f1_score(y_test, preds),
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(classification_report(y_test, preds, target_names=["Legit", "Fraud"]))
    return metrics


def train_xgb(X_train, y_train, X_test, y_test):
    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "scale_pos_weight": int((y_train == 0).sum() / (y_train == 1).sum()),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
        "random_state": 42,
    }
    with mlflow.start_run(run_name="xgboost"):
        mlflow.log_params(params)
        model = XGBClassifier(**params)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)], verbose=False)
        m = evaluate(model, X_test, y_test, "XGBoost")
        mlflow.log_metrics(m)
        mlflow.xgboost.log_model(model, "model",
                                  registered_model_name="fraud_xgb")
    return model


def train_lgbm(X_train, y_train, X_test, y_test):
    scale_pos = int((y_train == 0).sum() / (y_train == 1).sum())
    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "scale_pos_weight": scale_pos,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }
    with mlflow.start_run(run_name="lightgbm"):
        mlflow.log_params(params)
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)])
        m = evaluate(model, X_test, y_test, "LightGBM")
        mlflow.log_metrics(m)
        mlflow.lightgbm.log_model(model, "model",
                                   registered_model_name="fraud_lgbm")
    return model


if __name__ == "__main__":
    df = load_data()
    train_df, test_df = temporal_split(df)
    X_train, y_train = preprocess(train_df)
    X_test,  y_test  = preprocess(test_df)
    print(f"Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")
    print(f"Train fraud rate: {y_train.mean():.4%}  |  Test fraud rate: {y_test.mean():.4%}")
    xgb_model  = train_xgb(X_train, y_train, X_test, y_test)
    lgbm_model = train_lgbm(X_train, y_train, X_test, y_test)
