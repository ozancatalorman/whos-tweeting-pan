import json
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.features import build_input_frame, build_feature_transformer


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "combined"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# robust scorer (string labels safe)
MACRO_F1 = make_scorer(f1_score, average="macro")


def run_hpo(
    use_hashtags: bool = True,
    task: str = "gender",
    n_iter: int = 20,
):
    # 1) Load data
    X_text, X_hash, y, meta = load_dataset(dataset="combined", task=task)
    X_df = build_input_frame(X_text, X_hash, use_hashtags=use_hashtags)

    # 2) Pipeline = features -> classifier
    features = build_feature_transformer(use_hashtags=use_hashtags)
    clf = LogisticRegression(
        max_iter=3000,
        solver="liblinear",
        # n_jobs omitted (no effect with liblinear)
    )

    pipe = Pipeline(
        steps=[
            ("features", features),
            ("clf", clf),
        ]
    )

    # 3) Hyperparameter search space
    param_distributions = {
        # text tf-idf
        "features__text_tfidf__ngram_range": [(1, 1), (1, 2)],
        "features__text_tfidf__min_df": [1, 3, 5],
        "features__text_tfidf__max_df": [0.85, 0.9, 0.95],

        # logistic regression
        "clf__C": np.logspace(-1, 1, 7),  # 0.1 ... 10
        "clf__class_weight": [None, "balanced"],
    }

    # only add hashtag params if hashtags are enabled
    if use_hashtags:
        param_distributions["features__hashtags_tfidf__min_df"] = [1, 2, 3]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=MACRO_F1,      # <--- IMPORTANT change
        cv=skf,
        n_jobs=-1,
        verbose=2,
        random_state=42,
        refit=True,
        error_score="raise",   # fail fast if something is wrong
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

    # 4) Collect top 10 configs
    cv_res = search.cv_results_
    

    entries = []
    for rank, mean, std, params in zip(
        cv_res["rank_test_score"],
        cv_res["mean_test_score"],
        cv_res["std_test_score"],
        cv_res["params"],
    ):
        entries.append(
            {
                "rank": int(rank),
                "mean_test_score": float(mean),
                "std_test_score": float(std),
                "params": params,
            }
        )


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
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] HPO results -> {result_path}")


if __name__ == "__main__":
    run_hpo(use_hashtags=True, task="gender", n_iter=20)