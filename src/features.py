from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


def build_input_frame(
    X_text: np.ndarray,
    X_hashtags: Optional[np.ndarray] = None,
    use_hashtags: bool = True,
) -> pd.DataFrame:
    """
    Turning raw numpy arrays into a dataframe with columns that
    our feature transformer expects.

    - Creates a 'text' column.
    - If use_hashtags is True, also creates a 'hashtags' column
      (empty strings if X_hashtags is None).
    """
    if X_hashtags is None and use_hashtags:
        X_hashtags = np.array([""] * len(X_text), dtype=str)

    data = {"text": X_text}
    if use_hashtags:
        data["hashtags"] = X_hashtags

    return pd.DataFrame(data)


def build_feature_transformer(use_hashtags: bool = True) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - Applies TF-IDF to the 'text' column (word n-grams)
      - Optionally applies TF-IDF to the 'hashtags' column

    This transformer outputs a single sparse feature matrix.
    The classifier will be added separately in the training script.
    """
    transformers = []

    # main text TF-IDF
    text_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9,
        sublinear_tf=True,
    )
    transformers.append(("text_tfidf", text_tfidf, "text"))

    if use_hashtags:
        hashtags_tfidf = TfidfVectorizer(
            ngram_range=(1, 1),   # hashtags are short; unigrams are fine
            min_df=1,
            max_df=1.0,
            sublinear_tf=True,
        )
        transformers.append(("hashtags_tfidf", hashtags_tfidf, "hashtags"))

    col_tfm = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,  # keep it sparse
    )

    return col_tfm