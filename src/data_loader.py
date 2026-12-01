"""
Tiện ích đọc dữ liệu đã xử lý từ data/processed/.
"""

import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    EMBEDDINGS_PATH,
    LINKS_CATALOG_PATH,
    MOVIE_ID_INDEX_PATH,
    MOVIES_CONTENT_PATH,
    RATINGS_DATASET_PATH,
    TEST_RATINGS_PATH,
    TRAIN_RATINGS_PATH,
)


def load_movies_content() -> pd.DataFrame:
    """Đọc danh mục phim đã làm sạch (giữ nguyên chuỗi rỗng cho các cột text nếu cần)."""
    df = pd.read_csv(
        MOVIES_CONTENT_PATH,
        keep_default_na=False,
        na_values=[""],
    )
    for col in ("title", "original_title", "genres_text", "keywords_text", "overview", "tagline", "content_text"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    if "release_date" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_date"].astype(str).str[:4], errors="coerce")
    return df


def load_ratings_splits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc tập train_ratings.csv và test_ratings.csv."""
    train = pd.read_csv(TRAIN_RATINGS_PATH, keep_default_na=False, na_values=[""])
    test = pd.read_csv(TEST_RATINGS_PATH, keep_default_na=False, na_values=[""])
    return train, test


def load_all_ratings() -> pd.DataFrame:
    """Đọc toàn bộ ratings_dataset.csv."""
    return pd.read_csv(RATINGS_DATASET_PATH, keep_default_na=False, na_values=[""])


def load_links_catalog() -> pd.DataFrame:
    """Đọc bảng ánh xạ movieId <-> tmdbId."""
    return pd.read_csv(LINKS_CATALOG_PATH)


def load_embeddings() -> Tuple[np.ndarray, Dict[int, int]]:
    """
    Đọc ma trận embedding (N, D) float32 và ánh xạ tmdb_id (int) -> row_idx (int).
    """
    embeddings = np.load(EMBEDDINGS_PATH)
    with open(MOVIE_ID_INDEX_PATH, "r", encoding="utf-8") as f:
        raw_index = json.load(f)
    id_to_row = {int(k): int(v) for k, v in raw_index.items()}
    return embeddings, id_to_row
