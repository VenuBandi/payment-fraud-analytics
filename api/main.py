"""FastAPI fraud scoring endpoint."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import mlflow.pyfunc
import os

app = FastAPI(title="Payment Fraud Detector", version="1.0.0")

MODEL_URI = os.getenv("MODEL_URI", "models:/fraud_xgb/latest")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = mlflow.pyfunc.load_model(MODEL_URI)
    return _model


class Transaction(BaseModel):
    features: list[float]  # 30 PCA features + Time + Amount (scaled)

class ScoreResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    confidence: str


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction):
    if len(tx.features) != 30:
        raise HTTPException(status_code=422, detail="Expected 30 features (V1-V28 + Time + Amount)")
    model = get_model()
    import pandas as pd
    cols = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    X = pd.DataFrame([tx.features], columns=cols)
    proba = float(model.predict(X)[0])
    return ScoreResponse(
        fraud_probability=round(proba, 6),
        is_fraud=proba >= 0.5,
        confidence="high" if proba > 0.8 or proba < 0.2 else "medium",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
