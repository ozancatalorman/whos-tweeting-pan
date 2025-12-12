from pathlib import Path
from typing import Tuple

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def _get_filename(dataset: str) -> str:
    """
    Map logical dataset names to CSV filenames.
    """
    mapping = {
        "pan2017": "pan2017_train.csv",
        "pan2018": "pan2018_train.csv",
        "combined": "pan17_18_combined_train.csv",
    }
    if dataset not in mapping:
        raise ValueError(f"Unknown dataset '{dataset}'. "
                         f"Use one of {list(mapping.keys())}")
    return mapping[dataset]


def load_dataset(
    dataset: str = "combined",
    task: str = "gender",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load a dataset and return:
      X_text:      np.ndarray of shape (n_samples,)
      X_hashtags:  np.ndarray of shape (n_samples,)
      y:           np.ndarray of shape (n_samples,)
      meta:        DataFrame with author_id, lang, source, variety

    dataset: 'pan2017', 'pan2018', or 'combined'
    task:    'gender' or 'variety'
    """
    fname = _get_filename(dataset)
    path = PROC / fname
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    # labels
    if task == "gender":
        if "gender" not in df.columns:
            raise KeyError("Expected column 'gender' in dataset")
        y = df["gender"].astype(str).to_numpy()
    elif task == "variety":
        if "variety" not in df.columns:
            raise KeyError("Expected column 'variety' in dataset")
        # for combined, many varieties are NaN (PAN2018 has no variety)
        df = df.dropna(subset=["variety"]).copy()
        y = df["variety"].astype(str).to_numpy()
    else:
        raise ValueError("task must be 'gender' or 'variety'")

    # features
    if "text" not in df.columns:
        raise KeyError("Expected column 'text' in dataset")
    X_text = df["text"].astype(str).to_numpy()

    if "hashtags" in df.columns:
        X_hashtags = df["hashtags"].fillna("").astype(str).to_numpy()
    else:
        X_hashtags = np.array([""] * len(df), dtype=str)

    # meta for analysis / debugging
    meta_cols = [c for c in ["author_id", "lang", "source", "variety"] if c in df.columns]
    meta = df[meta_cols].copy()

    return X_text, X_hashtags, y, meta