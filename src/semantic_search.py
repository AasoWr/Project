"""
Giai đoạn 4: Tìm kiếm ngữ nghĩa đa ngôn ngữ (hỗ trợ tiếng Việt, tiếng Anh, ...)
sử dụng vector embedding từ intfloat/multilingual-e5-small.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.config import E5_MODEL_NAME, E5_QUERY_PREFIX, LOCAL_E5_DIR
from src.data_loader import load_embeddings, load_movies_content


class SemanticMovieSearcher:
    """Công cụ tìm kiếm ngữ nghĩa và gợi ý phim tương tự dựa trên E5 embeddings."""

    def __init__(
        self,
        movies: Optional[pd.DataFrame] = None,
        embeddings: Optional[np.ndarray] = None,
        id_to_row: Optional[Dict[int, int]] = None,
        model: Optional[SentenceTransformer] = None,
    ) -> None:
        self.movies = movies if movies is not None else load_movies_content()
        if embeddings is None or id_to_row is None:
            embeddings, id_to_row = load_embeddings()
        self.embeddings = embeddings  # (N, D) float32, đã chuẩn hóa L2
        self.id_to_row = id_to_row

        # Đảm bảo movies khớp thứ tự hàng của embeddings
        # Nếu movies có id khớp id_to_row, sắp lại theo row index để index trực tiếp O(1)
        self.movies = self.movies.copy()
        self.movies["_row_idx"] = self.movies["id"].map(self.id_to_row)
        self.movies = (
            self.movies.dropna(subset=["_row_idx"])
            .sort_values("_row_idx")
            .drop(columns=["_row_idx"])
            .reset_index(drop=True)
        )
        self.tmdb_ids = self.movies["id"].to_numpy(dtype=np.int64)
        self._model = model

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            source = str(LOCAL_E5_DIR) if LOCAL_E5_DIR.exists() else E5_MODEL_NAME
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = SentenceTransformer(source, device=device)
        return self._model

    def encode_query(self, query: str) -> np.ndarray:
        """Mã hóa câu truy vấn (có tiền tố 'query: ') thành vector L2-normalized (D,)."""
        text = query.strip()
        if not text:
            raise ValueError("Câu truy vấn tìm kiếm không được rỗng.")
        vec = self.model.encode(
            E5_QUERY_PREFIX + text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vec.astype(np.float32)

    def _apply_filters(
        self,
        genres: Optional[Sequence[str]] = None,
        language: Optional[str] = None,
        min_vote_count: int = 0,
        min_vote_average: float = 0.0,
        year_range: Optional[tuple] = None,
    ) -> np.ndarray:
        mask = np.ones(len(self.movies), dtype=bool)
        if genres:
            for g in genres:
                g_clean = g.strip()
                if g_clean:
                    mask &= self.movies["genres_text"].str.contains(g_clean, case=False, na=False).to_numpy()
        if language and language.strip():
            mask &= (self.movies["original_language"].fillna("") == language.strip()).to_numpy()
        if min_vote_count > 0 and "vote_count" in self.movies.columns:
            mask &= (self.movies["vote_count"].fillna(0).to_numpy() >= min_vote_count)
        if min_vote_average > 0.0 and "vote_average" in self.movies.columns:
            mask &= (self.movies["vote_average"].fillna(0).to_numpy() >= min_vote_average)
        if year_range is not None and "release_year" in self.movies.columns:
            y_min, y_max = year_range
            years = self.movies["release_year"].to_numpy()
            mask &= np.isfinite(years) & (years >= y_min) & (years <= y_max)
        return mask

    def search(
        self,
        query: str,
        top_k: int = 10,
        genres: Optional[Sequence[str]] = None,
        language: Optional[str] = None,
        min_vote_count: int = 0,
        min_vote_average: float = 0.0,
        year_range: Optional[tuple] = None,
    ) -> pd.DataFrame:
        """Tìm kiếm phim bằng câu truy vấn ngữ nghĩa (tiếng Việt hoặc đa ngôn ngữ)."""
        q_vec = self.encode_query(query)
        scores = self.embeddings @ q_vec  # cosine similarity vì đã L2-normalize

        mask = self._apply_filters(
            genres=genres,
            language=language,
            min_vote_count=min_vote_count,
            min_vote_average=min_vote_average,
            year_range=year_range,
        )
        valid_indices = np.flatnonzero(mask)
        if len(valid_indices) == 0:
            return self.movies.iloc[0:0].copy()

        masked_scores = scores[valid_indices]
        k = min(top_k, len(valid_indices))
        top_local = np.argpartition(masked_scores, -k)[-k:]
        top_local = top_local[np.argsort(masked_scores[top_local])[::-1]]
        top_rows = valid_indices[top_local]

        result = self.movies.iloc[top_rows].copy()
        result["semantic_score"] = scores[top_rows]
        return result.reset_index(drop=True)

    def similar_movies(self, tmdb_id: int, top_k: int = 10) -> pd.DataFrame:
        """Tìm top-K phim có nội dung tương tự với một phim cho trước theo TMDB ID."""
        row = self.id_to_row.get(int(tmdb_id))
        if row is None:
            raise KeyError(f"Không tìm thấy TMDB ID {tmdb_id} trong chỉ mục embedding.")

        target_vec = self.embeddings[row]
        scores = self.embeddings @ target_vec
        scores[row] = -np.inf  # loại bỏ chính phim đang xét

        k = min(top_k, len(scores) - 1)
        top_rows = np.argpartition(scores, -k)[-k:]
        top_rows = top_rows[np.argsort(scores[top_rows])[::-1]]

        result = self.movies.iloc[top_rows].copy()
        result["similarity_score"] = scores[top_rows]
        return result.reset_index(drop=True)
