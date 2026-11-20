"""SHAP explainability for fraud detection models."""
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PLOTS_DIR = Path(__file__).parent.parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def shap_summary(model, X: pd.DataFrame, model_name: str = "model"):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{model_name}_shap_summary.png", dpi=150)
    plt.close()
    print(f"Saved SHAP summary: {PLOTS_DIR}/{model_name}_shap_summary.png")
    return shap_values


def shap_waterfall(shap_values, X: pd.DataFrame, idx: int = 0, model_name: str = "model"):
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{model_name}_waterfall_{idx}.png", dpi=150)
    plt.close()
    print(f"Saved waterfall: {PLOTS_DIR}/{model_name}_waterfall_{idx}.png")


def top_fraud_drivers(shap_values, feature_names: list[str], top_n: int = 10) -> pd.DataFrame:
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    return (pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
              .sort_values("mean_abs_shap", ascending=False)
              .head(top_n)
              .reset_index(drop=True))
