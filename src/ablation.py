# src/ablation.py
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression

from src.data_loader import load_dataset
from src.features import build_input_frame, build_feature_transformer


ROOT = Path(__file__).resolve().parents[1]


def eval_setting(use_hashtags: bool, task: str = "gender", n_splits: int = 5, seed: int = 42):
    # Load combined dataset
    X_text, X_hash, y, meta = load_dataset(dataset="combined", task=task)

    # Build input frame (text + optional hashtags column)
    X_df = build_input_frame(X_text, X_hash, use_hashtags=use_hashtags)

    # Build feature transformer (TF-IDF for text + optional TF-IDF for hashtags)
    tfm = build_feature_transformer(use_hashtags=use_hashtags)
    X = tfm.fit_transform(X_df)

    # Simple baseline classifier
    clf = LogisticRegression(
        max_iter=2000,
        solver="liblinear",
        C=1.0,
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # IMPORTANT: use sklearn's built-in macro F1 scorer (prevents pos_label issues)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro", n_jobs=1, error_score="raise")

    return {
        "use_hashtags": use_hashtags,
        "f1_mean": float(np.mean(scores)),
        "f1_std": float(np.std(scores)),
        "fold_scores": [float(s) for s in scores],
    }


def main():
    out_dir = ROOT / "reports" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    res_with = eval_setting(use_hashtags=True)
    res_without = eval_setting(use_hashtags=False)

    out = {
        "ablation": {
            "with_hashtags": res_with,
            "without_hashtags": res_without,
        },
        "delta_f1_mean": float(res_with["f1_mean"] - res_without["f1_mean"]),
    }

    out_path = out_dir / "ablation_hashtags.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[ABLATION] Saved:", out_path)


if __name__ == "__main__":
    main()