import json
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.features import build_input_frame, build_feature_transformer


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "combined"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def macro_f1_scorer(estimator, X, y_true):
    """
    Custom scorer for RandomizedSearchCV.
    - Uses estimator.predict(X)
    - Computes macro-averaged F1 on string labels ('female', 'male').
    """
    y_pred = estimator.predict(X)
    return f1_score(y_true, y_pred, average="macro")


def run_hpo(
    use_hashtags: bool = True,
    task: str = "gender",
    n_iter: int = 20,
):
    # 1) Load data
    X_text, X_hash, y, meta = load_dataset(dataset="combined", task=task)
    X_df = build_input_frame(X_text, X_hash, use_hashtags=use_hashtags)

    # 2) Build feature transformer + classifier inside a Pipeline
    features = build_feature_transformer(use_hashtags=use_hashtags)
    clf = LogisticRegression(
        max_iter=3000,
        solver="liblinear",
        # n_jobs has no effect with liblinear, so we omit it
    )

    pipe = Pipeline(
        steps=[
            ("features", features),
            ("clf", clf),
        ]
    )

    # 3) Define hyperparameter search space
    param_distributions = {
        # text tf-idf
        "features__text_tfidf__ngram_range": [(1, 1), (1, 2)],
        "features__text_tfidf__min_df": [1, 3, 5],
        "features__text_tfidf__max_df": [0.85, 0.9, 0.95],
        # hashtags tf-idf (only used if present)
        "features__hashtags_tfidf__min_df": [1, 2, 3],
        # logistic regression
        "clf__C": np.logspace(-1, 1, 7),  # 0.1 ... 10
        "clf__class_weight": [None, "balanced"],
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=macro_f1_scorer,  # <--- custom scorer
        cv=skf,
        n_jobs=-1,
        verbose=2,
        random_state=42,
        refit=True,  # refit on full data at the end
    )

    print("Starting HPO...")
    search.fit(X_df, y)

    best_f1 = float(search.best_score_)
    best_params = search.best_params_

    print("\n=== HPO BEST RESULT ===")
    print(f"Best F1 macro (CV mean): {best_f1:.4f}")
    print("Best params:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    # 4) Collect top 10 configs for logging
    cv_res = search.cv_results_
    ranks = cv_res["rank_test_score"]
    means = cv_res["mean_test_score"]
    stds = cv_res["std_test_score"]
    params_list = cv_res["params"]

    entries = []
    for rank, mean, std, params in zip(ranks, means, stds, params_list):
        entries.append(
            {
                "rank": int(rank),
                "mean_test_score": float(mean),
                "std_test_score": float(std),
                "params": params,
            }
        )

    # sort by rank and keep top 10
    entries = sorted(entries, key=lambda e: e["rank"])[:10]

    # 5) Save best model + results
    best_model_path = RESULTS_DIR / "best_model_hpo.joblib"
    dump(search.best_estimator_, best_model_path)
    print(f"[SAVED] Best model -> {best_model_path}")

    result = {
        "task": task,
        "use_hashtags": use_hashtags,
        "n_iter": n_iter,
        "best_f1_mean": best_f1,
        "best_params": best_params,
        "top_configs": entries,
    }

    result_path = RESULTS_DIR / "hpo.json"
    with result_path.open("w") as f:
        json.dump(result, f, indent=2)

    print(f"[SAVED] HPO results -> {result_path}")


if __name__ == "__main__":
    run_hpo(use_hashtags=True, task="gender", n_iter=20)