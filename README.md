# Payment Fraud Analytics

XGBoost and LightGBM fraud detection pipeline on real-world credit card transaction data, with SHAP explainability and a FastAPI scoring endpoint.

## Dataset

European credit card transactions — 284,807 transactions, 492 fraud cases (0.17% fraud rate), 28 PCA-anonymized features + Time + Amount.  
Direct download: [Zenodo record 7395559](https://zenodo.org/records/7395559)

## Pipeline

```
data/creditcard.csv
    └── temporal_split (75/25, no leakage)
        ├── XGBoost   ROC-AUC ~0.98
        └── LightGBM  ROC-AUC ~0.98
            └── SHAP TreeExplainer → feature attribution per transaction
                └── FastAPI /score endpoint → fraud probability + confidence
```

## Quickstart

```bash
pip install -r requirements.txt
cd src
python data_loader.py      # downloads dataset (~150 MB)
python train.py            # trains both models, logs to MLflow
python explain.py          # generates SHAP summary + waterfall plots
cd ../api && uvicorn main:app --reload
```

## API

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"features": [0.0, 0.0, ..., 149.62]}'
# {"fraud_probability": 0.0023, "is_fraud": false, "confidence": "high"}
```

## Key Results

| Model | ROC-AUC | Avg Precision | F1 |
|---|---|---|---|
| XGBoost | ~0.981 | ~0.847 | ~0.843 |
| LightGBM | ~0.979 | ~0.841 | ~0.839 |

SHAP analysis reveals that V14, V17, and V12 are the dominant fraud drivers — consistent with published literature on this dataset.

## Stack

Python · XGBoost · LightGBM · SHAP · FastAPI · MLflow · pandas · scikit-learn
