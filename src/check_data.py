from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def load_csv(name: str) -> pd.DataFrame:
    path = PROC / name
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def check_duplicates(df: pd.DataFrame, label: str):
    print(f"\n=== Checking {label} ===")
    print(f"Rows: {len(df)}")

    # 1) duplicates by (author_id, lang)
    dup_mask = df.duplicated(subset=["author_id", "lang"], keep=False)
    dup_count = dup_mask.sum()
    print(f"Duplicate (author_id, lang) rows: {dup_count}")

    if dup_count > 0:
        print("Examples:")
        print(df.loc[dup_mask, ["author_id", "lang", "source"]].head(10))

    # 2) optional: exact text duplicates
    text_dup_mask = df.duplicated(subset=["text"], keep=False)
    text_dup_count = text_dup_mask.sum()
    print(f"Rows with duplicate 'text': {text_dup_count}")


def main():
    # adjust names if your files differ
    files = [
        ("PAN2017 train", "pan2017_train.csv"),
        ("PAN2018 train", "pan2018_train.csv"),
        ("Combined train", "pan17_18_combined_train.csv"),
    ]

    for label, fname in files:
        df = load_csv(fname)
        check_duplicates(df, label)


if __name__ == "__main__":
    main()