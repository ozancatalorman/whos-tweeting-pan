import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def safe_len(x) -> int:
    if pd.isna(x) or x is None:
        return 0
    return len(str(x))


def count_hashtags(x) -> int:
    if pd.isna(x) or x is None:
        return 0
    s = str(x).strip()
    if not s:
        return 0
    # hashtags stored as space-separated tokens in the pipeline
    return len([t for t in s.split() if t.strip()])


def save_bar(series: pd.Series, title: str, outpath: Path):
    ax = series.sort_values(ascending=False).plot(kind="bar")
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("count")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def save_hist(series: pd.Series, title: str, outpath: Path, bins: int = 50):
    plt.figure()
    plt.hist(series, bins=bins)
    plt.title(title)
    plt.xlabel("value")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="EDA for combined PAN dataset.")
    parser.add_argument(
        "--csv",
        type=str,
        default=str(ROOT / "data" / "processed" / "pan17_18_combined_train.csv"),
        help="Path to combined training CSV",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(ROOT / "reports"),
        help="Where to store EDA outputs",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    # Basic sanity
    needed = {"author_id", "lang", "gender", "text"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Add simple derived features for EDA
    df["text_len"] = df["text"].apply(safe_len)
    if "hashtags" in df.columns:
        df["hashtag_count"] = df["hashtags"].apply(count_hashtags)
    else:
        df["hashtag_count"] = 0

    # 1) Distributions
    save_bar(df["gender"].value_counts(), "Class distribution (gender)", fig_dir / "class_distribution_gender.png")
    save_bar(df["lang"].value_counts(), "Language distribution", fig_dir / "language_distribution.png")
    save_hist(df["text_len"], "Text length distribution (characters)", fig_dir / "text_length_hist.png", bins=60)
    save_hist(df["hashtag_count"], "Hashtag count distribution (per author)", fig_dir / "hashtag_count_hist.png", bins=40)

    # 2) Summary table
    summary = {
        "n_authors": [len(df)],
        "n_languages": [df["lang"].nunique()],
        "avg_text_len": [df["text_len"].mean()],
        "median_text_len": [df["text_len"].median()],
        "avg_hashtag_count": [df["hashtag_count"].mean()],
        "pct_no_hashtags": [(df["hashtag_count"] == 0).mean()],
    }
    summary_df = pd.DataFrame(summary)
    summary_path = tbl_dir / "eda_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # 3) Per-language gender counts
    pivot = pd.crosstab(df["lang"], df["gender"])
    pivot_path = tbl_dir / "gender_by_language.csv"
    pivot.to_csv(pivot_path)

    print("[EDA] Saved figures to:", fig_dir)
    print("[EDA] Saved tables to:", tbl_dir)


if __name__ == "__main__":
    main()