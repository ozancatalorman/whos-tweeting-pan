import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import html
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


# ---------- regexes for normalization ----------

URL_RE = re.compile(r"http\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """
    Simple normalization:
    - remove URLs
    - remove @mentions
    - collapse whitespace
    - handle hashtags separately in `split_text_and_hashtags`.
    """
    if text is None:
        return ""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_text_and_hashtags(raw_text: str):
    """
    Given raw tweet text:
    - extract hashtags into a separate string (space-separated, lowercased)
    - remove hashtags from the text
    - apply normalization to the remaining text
    Returns (clean_text, hashtags_str).
    """
    if raw_text is None:
        raw_text = ""

    # decode HTML entities like &gt;, &lt;, &amp;, &quot;, etc.
    raw_text = html.unescape(raw_text)

    # find hashtags like '#something'
    hashtags = HASHTAG_RE.findall(raw_text)
    hashtags_clean = " ".join(h.lower() for h in hashtags).strip()

    # remove hashtags from text
    text_without_tags = HASHTAG_RE.sub(" ", raw_text)

    # normalize remaining text (urls, mentions, whitespace)
    clean_text = normalize_text(text_without_tags)

    return clean_text, hashtags_clean


# ---------- PAN2017 training dataset parsing ----------

def parse_pan2017(train_root: Path) -> pd.DataFrame:
    """
    training root file: data/raw/pan17
    Expects subfolders like ar/, en/, es/, pt/
    each with *.xml and truth.txt (authorid:::gender:::variety).
    """
    records = []

    for lang_dir in train_root.iterdir():
        if not lang_dir.is_dir():
            continue

        truth_path = lang_dir / "truth.txt"
        if not truth_path.exists():
            print(f"[PAN2017] Skip {lang_dir} (no truth.txt)")
            continue

        lang_folder_name = lang_dir.name  # 'ar', 'en', 'es', 'pt'
        print(f"[PAN2017] Processing language folder: {lang_folder_name}")

        lang_code = lang_folder_name.lower()

        # truth.txt: authorid:::gender:::variety
        id_to_label = {}
        with truth_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(":::")
                if len(parts) != 3:
                    raise ValueError(f"Unexpected truth line in {truth_path}: {line}")
                author_id, gender, variety = parts
                id_to_label[author_id] = (gender, variety)

        # parse each author xml
        for xml_path in lang_dir.glob("*.xml"):
            author_id = xml_path.stem
            if author_id not in id_to_label:
                print(f"[PAN2017] WARNING: {author_id} has xml but no label in {truth_path}")
                continue

            gender, variety = id_to_label[author_id]

            tree = ET.parse(xml_path)
            root = tree.getroot()

            texts = []
            tags = []
            for doc in root.findall(".//document"):
                clean_txt, clean_tags = split_text_and_hashtags(doc.text or "")
                texts.append(clean_txt)
                if clean_tags:
                    tags.append(clean_tags)

            full_text = " ".join(texts).strip()
            hashtags = " ".join(tags).strip()

            records.append(
                {
                    "author_id": author_id,
                    "lang": lang_code,
                    "gender": gender,
                    "variety": variety,
                    "source": "pan2017_training",
                    "text": full_text,
                    "hashtags": hashtags,
                }
            )

    df = pd.DataFrame(records)
    print(f"[PAN2017] Parsed {len(df)} authors from training set")
    return df


# ---------- PAN2018 training dataset parsing ----------

def parse_pan2018(train_root: Path) -> pd.DataFrame:
    """
    training root file: data/raw/pan18
    Expects subfolders like ar/, en/, es/,
    each with <lang>.txt (authorid:::gender) and text/*.xml.
    """
    records = []

    for lang_dir in train_root.iterdir():
        if not lang_dir.is_dir():
            continue

        # find labels file: e.g. ar.txt / eng.txt / esp.txt
        txt_files = [p for p in lang_dir.glob("*.txt") if p.name.lower() != "truth.txt"]
        if not txt_files:
            print(f"[PAN2018] Skip {lang_dir} (no labels .txt)")
            continue
        labels_path = txt_files[0]

        lang_folder_name = lang_dir.name  # 'ar', 'en', 'es'
        print(f"[PAN2018] Processing language folder: {lang_folder_name}")

        lang_code = lang_folder_name.lower()

        # labels lines: authorid:::gender
        id_to_gender = {}
        with labels_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(":::")
                if len(parts) < 2:
                    raise ValueError(f"Unexpected line in {labels_path}: {line}")
                author_id, gender = parts[0], parts[1]
                id_to_gender[author_id] = gender

        text_dir = lang_dir / "text"
        if not text_dir.exists():
            raise FileNotFoundError(f"[PAN2018] Missing text/ folder under {lang_dir}")

        for xml_path in text_dir.glob("*.xml"):
            author_id = xml_path.stem
            if author_id not in id_to_gender:
                print(f"[PAN2018] WARNING: {author_id} has xml but no label in {labels_path}")
                continue

            gender = id_to_gender[author_id]

            tree = ET.parse(xml_path)
            root = tree.getroot()

            texts = []
            tags = []
            for doc in root.findall(".//document"):
                clean_txt, clean_tags = split_text_and_hashtags(doc.text or "")
                texts.append(clean_txt)
                if clean_tags:
                    tags.append(clean_tags)

            full_text = " ".join(texts).strip()
            hashtags = " ".join(tags).strip()

            records.append(
                {
                    "author_id": author_id,
                    "lang": lang_code,
                    "gender": gender,
                    "variety": None,  # PAN2018 training data has no variety label
                    "source": "pan2018_training",
                    "text": full_text,
                    "hashtags": hashtags,
                }
            )

    df = pd.DataFrame(records)
    print(f"[PAN2018] Parsed {len(df)} authors from training set")
    return df


# ---------- main: training-only preprocessing ----------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess PAN2017 & PAN2018 TRAINING sets into normalized CSVs."
    )
    parser.add_argument(
        "--pan2017_dir",
        type=str,
        required=True,
        help="Path to PAN2017 training root (e.g. data/raw/pan17)",
    )
    parser.add_argument(
        "--pan2018_dir",
        type=str,
        required=True,
        help="Path to PAN2018 training root (e.g. data/raw/pan18)",
    )
    parser.add_argument(
        "--processed_dir",
        type=str,
        default=str(ROOT / "data" / "processed"),
        help="Where to save processed CSVs",
    )
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1) parse raw training datasets
    pan2017_df = parse_pan2017(Path(args.pan2017_dir))
    pan2018_df = parse_pan2018(Path(args.pan2018_dir))

    # 2) save training-only tables (UTF-8 with BOM for Excel compatibility)
    pan2017_train_path = processed_dir / "pan2017_train.csv"
    pan2018_train_path = processed_dir / "pan2018_train.csv"
    pan2017_df.to_csv(pan2017_train_path, index=False, encoding="utf-8-sig")
    pan2018_df.to_csv(pan2018_train_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] PAN2017 TRAIN -> {pan2017_train_path}")
    print(f"[SAVE] PAN2018 TRAIN -> {pan2018_train_path}")

    # 3) combined training (2017 + 2018), dedup authors if overlapping
    combined = pd.concat([pan2017_df, pan2018_df], ignore_index=True)

    # if PAN2018 reuses 2017 authors, drop duplicates by (author_id, lang),
    # keeping the last occurrence (PAN2018, because of source name ordering).
    combined = combined.sort_values("source")
    combined = combined.drop_duplicates(subset=["author_id", "lang"], keep="last")

    combined_train_path = processed_dir / "pan17_18_combined_train.csv"
    combined.to_csv(combined_train_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] Combined TRAIN PAN2017+PAN2018 -> {combined_train_path}")


if __name__ == "__main__":
    main()