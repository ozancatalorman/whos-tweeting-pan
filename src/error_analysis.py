import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report, f1_score, make_scorer
from sklearn.linear_model import LogisticRegression

from src.data_loader import load_dataset
from src.features import build_input_frame, build_feature_transformer


ROOT = Path(__file__).resolve().parents[1]


def plot_confusion(cm, labels, outpath: Path, title: str):
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Error analysis for combined dataset.")
    parser.add_argument("--task", type=str, default="gender")
    parser.add_argument("--use_hashtags", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    out_dir = ROOT / "reports" / "analysis"
    fig_dir = ROOT / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_text, X_hash, y, meta = load_dataset(dataset="combined", task=args.task)
    meta_df = pd.DataFrame(meta)

    X_df = build_input_frame(X_text, X_hash, use_hashtags=args.use_hashtags)
    tfm = build_feature_transformer(use_hashtags=args.use_hashtags)
    X = tfm.fit_transform(X_df)

    clf = LogisticRegression(max_iter=3000, solver="liblinear", C=1.0)

    cv = StratifiedKFold(n_splits=args.splits, shuffle=True, random_state=args.seed)

    # cross-validated predictions for error analysis
    y_pred = cross_val_predict(clf, X, y, cv=cv, n_jobs=1)

    labels = sorted(list(set(y)))
    cm = confusion_matrix(y, y_pred, labels=labels)

    # Save confusion matrix figure
    cm_path = fig_dir / "confusion_matrix.png"
    plot_confusion(cm, labels, cm_path, title="Confusion Matrix (CV predictions)")

    # Classification report
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    report_path = out_dir / "classification_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Per-language performance (macro F1)
    if "lang" in meta_df.columns:
        per_lang = []
        for lang, idx in meta_df.groupby("lang").groups.items():
            f1 = f1_score(np.array(y)[list(idx)], np.array(y_pred)[list(idx)], average="macro")
            per_lang.append({"lang": lang, "macro_f1": float(f1), "n": int(len(idx))})
        per_lang_df = pd.DataFrame(per_lang).sort_values("macro_f1", ascending=False)
        per_lang_csv = out_dir / "per_language_f1.csv"
        per_lang_df.to_csv(per_lang_csv, index=False)
    else:
        per_lang_csv = None

    # Misclassified examples (qualitative)
    wrong = (np.array(y_pred) != np.array(y))
    wrong_idx = np.where(wrong)[0]

    # A compact table for manual inspection
    mis = pd.DataFrame({
        "author_id": meta_df.get("author_id", pd.Series([None]*len(meta_df))),
        "lang": meta_df.get("lang", pd.Series([None]*len(meta_df))),
        "true": np.array(y),
        "pred": np.array(y_pred),
        "text_snippet": [t[:280].replace("\n", " ") for t in X_text],
        "hashtags": X_hash,
    })
    mis = mis.iloc[wrong_idx].copy()

    # Top 50 misclassifications (for report narrative)
    mis_path = out_dir / "misclassified_examples_top50.csv"
    mis.head(50).to_csv(mis_path, index=False)

    summary = {
        "task": args.task,
        "use_hashtags": args.use_hashtags,
        "macro_f1_overall": float(f1_score(y, y_pred, average="macro")),
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm.tolist(),
        "saved": {
            "confusion_matrix_fig": str(cm_path),
            "classification_report_json": str(report_path),
            "per_language_f1_csv": str(per_lang_csv) if per_lang_csv else None,
            "misclassified_top50_csv": str(mis_path),
        }
    }

    summary_path = out_dir / "error_analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[ERROR] Overall macro F1:", summary["macro_f1_overall"])
    print("[ERROR] Saved:", summary_path)
    print("[ERROR] Confusion matrix fig:", cm_path)
    print("[ERROR] Misclassified examples:", mis_path)


if __name__ == "__main__":
    main()