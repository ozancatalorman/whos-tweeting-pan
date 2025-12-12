import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.data_loader import load_dataset
from src.features import build_input_frame, build_feature_transformer


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "combined"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def train_baseline(use_hashtags=True, task="gender"):
    # Load dataset
    X_text, X_hash, y, meta = load_dataset(dataset="combined", task=task)

    # Build input frame for transformer
    X_df = build_input_frame(X_text, X_hash, use_hashtags=use_hashtags)

    # Build transformer (TF-IDF)
    tfm = build_feature_transformer(use_hashtags=use_hashtags)

    # Create classifier
    clf = LogisticRegression(
        max_iter=3000,
        n_jobs=-1,
        solver="liblinear",
    )

    # Stratified 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    fold = 1

    for train_idx, val_idx in skf.split(X_df, y):
        X_train = X_df.iloc[train_idx]
        X_val = X_df.iloc[val_idx]
        y_train = y[train_idx]
        y_val = y[val_idx]

        # Fit transformer + classifier
        X_train_feats = tfm.fit_transform(X_train)
        X_val_feats = tfm.transform(X_val)

        clf.fit(X_train_feats, y_train)
        y_pred = clf.predict(X_val_feats)

        score = f1_score(y_val, y_pred, average="macro")
        fold_scores.append(score)
        print(f"Fold {fold} F1: {score:.4f}")
        fold += 1

    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))

    print(f"\n=== BASELINE RESULTS ===")
    print(f"F1 macro mean: {mean_f1:.4f}")
    print(f"F1 macro std:  {std_f1:.4f}")

    # Save the summary
    result_path = RESULTS_DIR / "baseline.json"
    with result_path.open("w") as f:
        json.dump(
            {
                "task": task,
                "use_hashtags": use_hashtags,
                "f1_mean": mean_f1,
                "f1_std": std_f1,
                "fold_scores": fold_scores,
            },
            f,
            indent=2,
        )

    print(f"[SAVED] Results -> {result_path}")



if __name__ == "__main__":
    train_baseline(use_hashtags=True, task="gender")