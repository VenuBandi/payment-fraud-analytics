"""Download and load the CreditTransAct fraud dataset from Mendeley."""
import os
import requests
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
ZENODO_URL = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"
LOCAL_CSV = DATA_DIR / "creditcard.csv"


def download_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    if LOCAL_CSV.exists():
        print(f"Dataset already present: {LOCAL_CSV}")
        return
    print("Downloading dataset from Zenodo (~150 MB)...")
    with requests.get(ZENODO_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(LOCAL_CSV, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"Saved to {LOCAL_CSV}")


def load_data() -> pd.DataFrame:
    if not LOCAL_CSV.exists():
        download_dataset()
    df = pd.read_csv(LOCAL_CSV)
    print(f"Loaded {len(df):,} transactions | fraud rate: {df['Class'].mean():.4%}")
    return df


def temporal_split(df: pd.DataFrame, train_frac: float = 0.75):
    """Split by row order (proxy for time) — no leakage."""
    cutoff = int(len(df) * train_frac)
    return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()


if __name__ == "__main__":
    df = load_data()
    train, test = temporal_split(df)
    print(f"Train: {len(train):,}  |  Test: {len(test):,}")
