"""
Giai đoạn 6: Hệ thống gợi ý kết hợp (Hybrid Recommender)
Kết hợp giữa:
  - Biểu diễn ngữ nghĩa đa ngôn ngữ (Multilingual E5 Content-Based User Profile & E5-KNN)
  - Collaborative Filtering (BiasedSVD / ItemKNN)

Ưu điểm:
  - Khai thác được hành vi cộng tác cho các phim phổ biến/đã có lịch sử
  - Xử lý mượt bài toán cold-start item (phim mới chưa có trong tập train CF)
  - Hỗ trợ tìm kiếm ngữ nghĩa tiếng Việt có cá nhân hóa theo hồ sơ người dùng
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.collaborative_filtering import BaseCFModel
from src.config import MAX_RATING, MIN_RATING


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr, dtype=np.float32)
    lo = float(np.min(arr[valid]))
    hi = float(np.max(arr[valid]))
    if hi - lo < 1e-8:
        out = np.zeros_like(arr, dtype=np.float32)
        out[valid] = 0.5
        return out
    out = np.zeros_like(arr, dtype=np.float32)
    out[valid] = (arr[valid] - lo) / (hi - lo)
    return out


class ContentBasedE5Recommender:
    """
    Mô hình gợi ý thuần nội dung dựa trên vector Multilingual E5:
      - Xếp hạng Top-K: cosine similarity giữa hồ sơ ngữ nghĩa user và vector phim
      - Dự đoán điểm (RMSE/MAE): E5-KNN trên các phim người dùng đã đánh giá
    """

    name = "ContentBased-E5"

    def __init__(
        self,
        embeddings: np.ndarray,
        id_to_row: Dict[int, int],
        links_df: pd.DataFrame,
        k_neighbors: int = 20,
    ) -> None:
        self.embeddings = embeddings
        self.id_to_row = id_to_row
        self.k_neighbors = k_neighbors

        # Ánh xạ movieId <-> tmdbId <-> row_idx
        self.movie_to_tmdb: Dict[int, int] = dict(
            zip(links_df["movieId"].astype(int), links_df["tmdbId"].astype(int))
        )
        self.tmdb_to_movie: Dict[int, int] = {v: k for k, v in self.movie_to_tmdb.items()}

        self.global_mean: float = 3.5
        self.user_means: Dict[int, float] = {}
        self.user_profiles: Dict[int, np.ndarray] = {}
        self.user_history: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # user -> (emb_rows, ratings)
        self.user_seen_movies: Dict[int, set] = {}
        self.user_seen_tmdbs: Dict[int, set] = {}

    def update_user_from_tmdb_ratings(
        self,
        user_id: int,
        tmdb_ids: List[int],
        ratings: List[float],
        seen_movie_ids: Optional[set] = None,
    ) -> None:
        """Cập nhật vector hồ sơ E5 của một user theo danh sách (tmdb_id, rating)."""
        uid = int(user_id)
        if not tmdb_ids:
            self.user_means.pop(uid, None)
            self.user_profiles.pop(uid, None)
            self.user_history.pop(uid, None)
            self.user_seen_movies.pop(uid, None)
            self.user_seen_tmdbs.pop(uid, None)
            return

        r_all = np.asarray(ratings, dtype=np.float32)
        self.user_means[uid] = float(r_all.mean())
        self.user_seen_tmdbs[uid] = {int(t) for t in tmdb_ids}
        if seen_movie_ids is not None:
            self.user_seen_movies[uid] = set(seen_movie_ids)
        else:
            self.user_seen_movies[uid] = {
                self.tmdb_to_movie[int(t)] for t in tmdb_ids if int(t) in self.tmdb_to_movie
            }

        rows, valid_ratings = [], []
        for tmdb_id, r in zip(tmdb_ids, r_all):
            row = self.id_to_row.get(int(tmdb_id))
            if row is not None:
                rows.append(row)
                valid_ratings.append(float(r))

        if not rows:
            self.user_profiles.pop(uid, None)
            self.user_history.pop(uid, None)
            return

        rows_arr = np.asarray(rows, dtype=np.int64)
        r_arr = np.asarray(valid_ratings, dtype=np.float32)
        self.user_history[uid] = (rows_arr, r_arr)

        # Trọng số ưu tiên các phim user đánh giá tích cực
        weights = np.maximum(r_arr - 2.5, 0.0)
        if float(weights.sum()) <= 1e-6:
            weights = r_arr
        vecs = self.embeddings[rows_arr]
        profile = (weights[:, None] * vecs).sum(axis=0)
        norm = float(np.linalg.norm(profile))
        if norm > 1e-8:
            profile = profile / norm
        self.user_profiles[uid] = profile.astype(np.float32)

    def fit(self, train_df: pd.DataFrame) -> "ContentBasedE5Recommender":
        self.global_mean = float(train_df["rating"].mean())
        self.user_means.clear()
        self.user_profiles.clear()
        self.user_history.clear()
        self.user_seen_movies.clear()
        self.user_seen_tmdbs.clear()

        for uid, grp in train_df.groupby("userId"):
            self.update_user_from_tmdb_ratings(
                user_id=int(uid),
                tmdb_ids=grp["tmdbId"].astype(int).tolist(),
                ratings=grp["rating"].to_numpy(dtype=np.float32).tolist(),
                seen_movie_ids=set(grp["movieId"].astype(int).tolist()),
            )

        return self

    def predict_pair(self, user_id: int, movie_id: int, tmdb_id: Optional[int] = None) -> float:
        u_mean = self.user_means.get(user_id, self.global_mean)
        if tmdb_id is None:
            tmdb_id = self.movie_to_tmdb.get(int(movie_id))
        if tmdb_id is None:
            return u_mean
        row = self.id_to_row.get(int(tmdb_id))
        hist = self.user_history.get(user_id)
        if row is None or hist is None:
            return u_mean

        hist_rows, hist_ratings = hist
        sims = np.maximum(0.0, self.embeddings[hist_rows] @ self.embeddings[row])
        if len(sims) > self.k_neighbors:
            top_k = np.argpartition(sims, -self.k_neighbors)[-self.k_neighbors:]
            sims = sims[top_k]
            hist_ratings = hist_ratings[top_k]

        denom = float(sims.sum())
        if denom <= 1e-8:
            return u_mean
        pred = u_mean + float(np.dot(sims, hist_ratings - u_mean)) / denom
        return float(np.clip(pred, MIN_RATING, MAX_RATING))

    def predict_ratings(self, df: pd.DataFrame) -> np.ndarray:
        tmdbs = df["tmdbId"] if "tmdbId" in df.columns else [None] * len(df)
        preds = [
            self.predict_pair(int(u), int(m), int(t) if t is not None and pd.notna(t) else None)
            for u, m, t in zip(df["userId"], df["movieId"], tmdbs)
        ]
        return np.clip(np.asarray(preds, dtype=np.float32), MIN_RATING, MAX_RATING)

    def score_candidates(self, user_id: int, candidate_tmdb_ids: np.ndarray) -> np.ndarray:
        """Tính điểm cosine similarity cho danh sách tmdb_id ứng viên."""
        profile = self.user_profiles.get(int(user_id))
        if profile is None:
            return np.zeros(len(candidate_tmdb_ids), dtype=np.float32)

        rows = np.array([self.id_to_row.get(int(t), -1) for t in candidate_tmdb_ids], dtype=np.int64)
        valid = rows >= 0
        scores = np.full(len(candidate_tmdb_ids), -1.0, dtype=np.float32)
        if np.any(valid):
            scores[valid] = self.embeddings[rows[valid]] @ profile
        return scores


class HybridRecommender:
    """
    Kết hợp tuyến tính giữa Collaborative Filtering và Content-Based (Multilingual E5).
      - alpha = 1.0 -> thuần CF
      - alpha = 0.0 -> thuần Content-Based (E5)
      - 0 < alpha < 1 -> Hybrid (tự động fallback về E5 cho cold-start items)
    """

    def __init__(
        self,
        cf_model: BaseCFModel,
        cb_model: ContentBasedE5Recommender,
        alpha: float = 0.7,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha phải nằm trong [0.0, 1.0].")
        self.cf_model = cf_model
        self.cb_model = cb_model
        self.alpha = alpha
        self.name = f"Hybrid({cf_model.name}+E5, alpha={alpha:.2f})"

    def predict_ratings(self, df: pd.DataFrame) -> np.ndarray:
        cf_preds = self.cf_model.predict_ratings(df)
        cb_preds = self.cb_model.predict_ratings(df)

        known_items = self.cf_model.item_to_idx
        is_known = df["movieId"].astype(int).isin(known_items).to_numpy()
        hybrid_preds = np.where(
            is_known,
            self.alpha * cf_preds + (1.0 - self.alpha) * cb_preds,
            cb_preds,  # fallback cho cold-start item
        )
        return np.clip(hybrid_preds, MIN_RATING, MAX_RATING).astype(np.float32)

    def recommend_for_user(
        self,
        user_id: int,
        candidate_movie_ids: np.ndarray,
        candidate_tmdb_ids: np.ndarray,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Trả về (top_movie_ids, hybrid_scores, cf_norm_scores, cb_norm_scores)
        cho danh sách ứng viên.
        """
        # 1. Điểm CF trên các phim biết trong train
        known_mids, known_cf_scores = self.cf_model.score_all_known_items(int(user_id))
        cf_lookup = dict(zip(known_mids.tolist(), known_cf_scores.tolist()))
        cf_raw = np.array([cf_lookup.get(int(m), np.nan) for m in candidate_movie_ids], dtype=np.float32)

        # 2. Điểm Content-Based E5 trên toàn bộ ứng viên
        cb_raw = self.cb_model.score_candidates(int(user_id), candidate_tmdb_ids)

        cf_norm = _minmax_norm(cf_raw)
        cb_norm = _minmax_norm(cb_raw)

        has_cf = np.isfinite(cf_raw)
        # Với cold-start item (chưa có trong tập train CF), dùng mức trung tính (0.5)
        # nhân với alpha nếu alpha < 1.0, hoặc 0.0 khi alpha == 1.0 (thuần CF)
        cf_fallback = 0.5 if self.alpha < 1.0 else 0.0
        cf_effective = np.where(has_cf, cf_norm, cf_fallback)
        hybrid = (self.alpha * cf_effective + (1.0 - self.alpha) * cb_norm).astype(np.float32)

        if exclude_seen:
            seen = self.cb_model.user_seen_movies.get(int(user_id), set())
            if seen:
                seen_mask = np.isin(candidate_movie_ids, list(seen))
                hybrid[seen_mask] = -np.inf
            seen_tmdbs = self.cb_model.user_seen_tmdbs.get(int(user_id), set())
            if seen_tmdbs:
                seen_tmdb_mask = np.isin(candidate_tmdb_ids, list(seen_tmdbs))
                hybrid[seen_tmdb_mask] = -np.inf

        k = min(top_k, len(hybrid))
        top_idx = np.argpartition(hybrid, -k)[-k:]
        top_idx = top_idx[np.argsort(hybrid[top_idx])[::-1]]

        return (
            candidate_movie_ids[top_idx],
            hybrid[top_idx],
            cf_norm[top_idx],
            cb_norm[top_idx],
        )
