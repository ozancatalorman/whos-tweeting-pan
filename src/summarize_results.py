from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "combined"


def load_json(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as f:
        return json.load(f)


def summarize():
    baseline = load_json("baseline.json")
    hpo = load_json("hpo.json")

    base_f1 = baseline["f1_mean"]
    base_std = baseline["f1_std"]
    hpo_f1 = hpo["best_f1_mean"]

    abs_gain = hpo_f1 - base_f1
    rel_gain = (abs_gain / base_f1) * 100.0

    print("\n=== SUMMARY (combined dataset, gender) ===")
    print(f"Baseline F1 (mean ± std): {base_f1:.4f} ± {base_std:.4f}")
    print(f"HPO best F1 (mean):       {hpo_f1:.4f}")
    print(f"Absolute gain:            {abs_gain:.4f}")
    print(f"Relative gain:            {rel_gain:.2f}%")

    # Markdown table for research sheet
    md = []
    md.append("| Model          | F1 macro mean | F1 std | Notes |")
    md.append("|---------------|--------------:|-------:|-------|")
    md.append(
        f"| Baseline       | {base_f1:.4f} | {base_std:.4f} | "
        f"TF-IDF(text+hashtags) + Logistic Regression |"
    )
    md.append(
        f"| HPO (best)     | {hpo_f1:.4f} | n/a    | "
        f"Tuned C, TF-IDF ngram/min_df/max_df, class_weight |"
    )
    md.append("")
    md.append(f"Absolute improvement in F1: **{abs_gain:.4f}**")
    md.append(f"Relative improvement: **{rel_gain:.2f}%**")

    summary_path = RESULTS_DIR / "summary_for_sheet.md"
    with summary_path.open("w") as f:
        f.write("\n".join(md))

    print(f"\n[SAVED] Markdown summary -> {summary_path}")


if __name__ == "__main__":
    summarize()