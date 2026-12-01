"""
Giai đoạn 5: Các mô hình Collaborative Filtering (CF)
  1. BiasBaselineCF: mô hình cơ sở (global mean + user bias + item bias)
  2. ItemKNNCF: lọc cộng tác dựa trên độ tương đồng giữa các phim (có shrinkage)
  3. BiasedSVDCF: phân rã ma trận có bias (huấn luyện bằng ALS chính quy hóa)

Tất cả mô hình làm việc trên (userId, movieId, rating) từ train_ratings.csv,
hỗ trợ cả:
  - predict_ratings(df) -> dự đoán điểm (RMSE / MAE)
  - score_user_items(user_id, candidate_movie_ids) -> xếp hạng Top-K
"""

from pathlib import Path
import pickle
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import MAX_RATING, MIN_RATING


def _build_id_maps(train_df: pd.DataFrame) -> Tuple[Dict[int, int], Dict[int, int], np.ndarray, np.ndarray]:
    unique_users = np.sort(train_df["userId"].unique())
    unique_items = np.sort(train_df["movieId"].unique())
    user_to_idx = {int(u): idx for idx, u in enumerate(unique_users)}
    item_to_idx = {int(i): idx for idx, i in enumerate(unique_items)}
    return user_to_idx, item_to_idx, unique_users, unique_items


class BaseCFModel:
    """Lớp cơ sở cho các mô hình Collaborative Filtering."""

    name: str = "BaseCF"

    def fit(self, train_df: pd.DataFrame) -> "BaseCFModel":
        raise NotImplementedError

    def predict_pair(self, user_id: int, movie_id: int) -> float:
        raise NotImplementedError

    def predict_ratings(self, df: pd.DataFrame) -> np.ndarray:
        preds = np.array(
            [self.predict_pair(int(u), int(m)) for u, m in zip(df["userId"], df["movieId"])],
            dtype=np.float32,
        )
        return np.clip(preds, MIN_RATING, MAX_RATING)

    def score_all_known_items(self, user_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Trả về (movie_ids, scores) cho toàn bộ phim có trong tập train."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "BaseCFModel":
        with open(path, "rb") as f:
            return pickle.load(f)


class BiasBaselineCF(BaseCFModel):
    """Mô hình cơ sở r_hat(u, i) = mu + b_u + b_i với chính quy hóa L2."""

    name = "BiasBaseline"

    def __init__(self, reg_u: float = 10.0, reg_i: float = 10.0, n_iters: int = 10) -> None:
        self.reg_u = reg_u
        self.reg_i = reg_i
        self.n_iters = n_iters
        self.global_mean: float = 3.5
        self.user_bias: np.ndarray = np.array([])
        self.item_bias: np.ndarray = np.array([])
        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.known_movie_ids: np.ndarray = np.array([], dtype=np.int64)

    def fit(self, train_df: pd.DataFrame) -> "BiasBaselineCF":
        self.user_to_idx, self.item_to_idx, users, items = _build_id_maps(train_df)
        self.known_movie_ids = items
        n_u, n_i = len(users), len(items)

        u_idx = train_df["userId"].map(self.user_to_idx).to_numpy()
        i_idx = train_df["movieId"].map(self.item_to_idx).to_numpy()
        r = train_df["rating"].to_numpy(dtype=np.float64)

        self.global_mean = float(r.mean())
        self.user_bias = np.zeros(n_u, dtype=np.float64)
        self.item_bias = np.zeros(n_i, dtype=np.float64)

        u_counts = np.bincount(u_idx, minlength=n_u)
        i_counts = np.bincount(i_idx, minlength=n_i)

        for _ in range(self.n_iters):
            res_i = r - self.global_mean - self.user_bias[u_idx]
            self.item_bias = np.bincount(i_idx, weights=res_i, minlength=n_i) / (i_counts + self.reg_i)

            res_u = r - self.global_mean - self.item_bias[i_idx]
            self.user_bias = np.bincount(u_idx, weights=res_u, minlength=n_u) / (u_counts + self.reg_u)

        return self

    def predict_pair(self, user_id: int, movie_id: int) -> float:
        u = self.user_to_idx.get(user_id)
        i = self.item_to_idx.get(movie_id)
        bu = self.user_bias[u] if u is not None else 0.0
        bi = self.item_bias[i] if i is not None else 0.0
        return float(np.clip(self.global_mean + bu + bi, MIN_RATING, MAX_RATING))

    def score_all_known_items(self, user_id: int) -> Tuple[np.ndarray, np.ndarray]:
        u = self.user_to_idx.get(user_id)
        bu = self.user_bias[u] if u is not None else 0.0
        scores = np.clip(self.global_mean + bu + self.item_bias, MIN_RATING, MAX_RATING).astype(np.float32)
        return self.known_movie_ids, scores


class BiasedSVDCF(BaseCFModel):
    """
    Matrix Factorization có bias: r_hat(u, i) = mu + b_u + b_i + p_u^T q_i.
    Huấn luyện bằng Alternating Least Squares (ALS) chính quy hóa L2.
    """

    name = "BiasedSVD"

    def __init__(
        self,
        n_factors: int = 40,
        reg: float = 0.08,
        reg_bias: float = 8.0,
        n_epochs: int = 15,
        seed: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.reg = reg
        self.reg_bias = reg_bias
        self.n_epochs = n_epochs
        self.seed = seed

        self.global_mean: float = 3.5
        self.user_bias: np.ndarray = np.array([])
        self.item_bias: np.ndarray = np.array([])
        self.P: np.ndarray = np.array([])
        self.Q: np.ndarray = np.array([])
        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.known_movie_ids: np.ndarray = np.array([], dtype=np.int64)

    def fit(self, train_df: pd.DataFrame) -> "BiasedSVDCF":
        self.user_to_idx, self.item_to_idx, users, items = _build_id_maps(train_df)
        self.known_movie_ids = items
        n_u, n_i = len(users), len(items)

        u_idx = train_df["userId"].map(self.user_to_idx).to_numpy()
        i_idx = train_df["movieId"].map(self.item_to_idx).to_numpy()
        r = train_df["rating"].to_numpy(dtype=np.float64)

        self.global_mean = float(r.mean())
        self.user_bias = np.zeros(n_u, dtype=np.float64)
        self.item_bias = np.zeros(n_i, dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        self.P = rng.normal(0.0, 0.05, size=(n_u, self.n_factors))
        self.Q = rng.normal(0.0, 0.05, size=(n_i, self.n_factors))

        # Gom chỉ số theo từng user và từng item để giải ALS nhanh
        order_u = np.argsort(u_idx, kind="mergesort")
        u_sorted = u_idx[order_u]
        u_items = i_idx[order_u]
        u_ratings = r[order_u]
        u_splits = np.flatnonzero(np.diff(u_sorted)) + 1
        u_bounds = np.concatenate(([0], u_splits, [len(u_sorted)]))

        order_i = np.argsort(i_idx, kind="mergesort")
        i_sorted = i_idx[order_i]
        i_users = u_idx[order_i]
        i_ratings = r[order_i]
        i_splits = np.flatnonzero(np.diff(i_sorted)) + 1
        i_bounds = np.concatenate(([0], i_splits, [len(i_sorted)]))

        u_counts = np.bincount(u_idx, minlength=n_u)
        i_counts = np.bincount(i_idx, minlength=n_i)
        eye_k = np.eye(self.n_factors, dtype=np.float64)

        for _ in range(self.n_epochs):
            # 1. Cập nhật bias
            dot_ui = np.sum(self.P[u_idx] * self.Q[i_idx], axis=1)
            res_bu = r - self.global_mean - self.item_bias[i_idx] - dot_ui
            self.user_bias = np.bincount(u_idx, weights=res_bu, minlength=n_u) / (u_counts + self.reg_bias)

            res_bi = r - self.global_mean - self.user_bias[u_idx] - dot_ui
            self.item_bias = np.bincount(i_idx, weights=res_bi, minlength=n_i) / (i_counts + self.reg_bias)

            # 2. Cập nhật P (vector ẩn của user)
            for u in range(n_u):
                s, e = u_bounds[u], u_bounds[u + 1]
                if s == e:
                    continue
                items_u = u_items[s:e]
                Q_u = self.Q[items_u]
                target = u_ratings[s:e] - self.global_mean - self.user_bias[u] - self.item_bias[items_u]
                A = Q_u.T @ Q_u + (self.reg * (e - s)) * eye_k
                b = Q_u.T @ target
                self.P[u] = np.linalg.solve(A, b)

            # 3. Cập nhật Q (vector ẩn của item)
            for i in range(n_i):
                s, e = i_bounds[i], i_bounds[i + 1]
                if s == e:
                    continue
                users_i = i_users[s:e]
                P_i = self.P[users_i]
                target = i_ratings[s:e] - self.global_mean - self.user_bias[users_i] - self.item_bias[i]
                A = P_i.T @ P_i + (self.reg * (e - s)) * eye_k
                b = P_i.T @ target
                self.Q[i] = np.linalg.solve(A, b)

        return self

    def predict_pair(self, user_id: int, movie_id: int) -> float:
        u = self.user_to_idx.get(user_id)
        i = self.item_to_idx.get(movie_id)
        if u is None and i is None:
            return float(self.global_mean)
        if u is None:
            return float(np.clip(self.global_mean + self.item_bias[i], MIN_RATING, MAX_RATING))
        if i is None:
            return float(np.clip(self.global_mean + self.user_bias[u], MIN_RATING, MAX_RATING))
        pred = self.global_mean + self.user_bias[u] + self.item_bias[i] + float(self.P[u] @ self.Q[i])
        return float(np.clip(pred, MIN_RATING, MAX_RATING))

    def score_all_known_items(self, user_id: int) -> Tuple[np.ndarray, np.ndarray]:
        u = self.user_to_idx.get(user_id)
        if u is None:
            scores = np.clip(self.global_mean + self.item_bias, MIN_RATING, MAX_RATING).astype(np.float32)
            return self.known_movie_ids, scores
        scores = self.global_mean + self.user_bias[u] + self.item_bias + (self.Q @ self.P[u])
        scores = np.clip(scores, MIN_RATING, MAX_RATING).astype(np.float32)
        return self.known_movie_ids, scores


class ItemKNNCF(BaseCFModel):
    """
    Item-based Collaborative Filtering sử dụng Cosine Similarity trên ma trận
    đã trừ trung bình theo người dùng + hệ số co (shrinkage).
    """

    name = "ItemKNN"

    def __init__(self, k_neighbors: int = 40, shrinkage: float = 25.0) -> None:
        self.k_neighbors = k_neighbors
        self.shrinkage = shrinkage

        self.global_mean: float = 3.5
        self.user_means: np.ndarray = np.array([])
        self.item_means: np.ndarray = np.array([])
        self.R_dev: Optional[sparse.csr_matrix] = None
        self.sim_matrix: Optional[np.ndarray] = None
        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.known_movie_ids: np.ndarray = np.array([], dtype=np.int64)

    def fit(self, train_df: pd.DataFrame) -> "ItemKNNCF":
        self.user_to_idx, self.item_to_idx, users, items = _build_id_maps(train_df)
        self.known_movie_ids = items
        n_u, n_i = len(users), len(items)

        u_idx = train_df["userId"].map(self.user_to_idx).to_numpy()
        i_idx = train_df["movieId"].map(self.item_to_idx).to_numpy()
        r = train_df["rating"].to_numpy(dtype=np.float64)

        self.global_mean = float(r.mean())
        u_counts = np.bincount(u_idx, minlength=n_u)
        u_sums = np.bincount(u_idx, weights=r, minlength=n_u)
        self.user_means = np.where(u_counts > 0, u_sums / np.maximum(u_counts, 1), self.global_mean)

        i_counts = np.bincount(i_idx, minlength=n_i)
        i_sums = np.bincount(i_idx, weights=r, minlength=n_i)
        self.item_means = np.where(i_counts > 0, i_sums / np.maximum(i_counts, 1), self.global_mean)

        dev = (r - self.user_means[u_idx]).astype(np.float32)
        self.R_dev = sparse.csr_matrix((dev, (u_idx, i_idx)), shape=(n_u, n_i), dtype=np.float32)

        # Tính cosine similarity giữa các phim
        norms = np.sqrt(self.R_dev.power(2).sum(axis=0)).A1
        norms[norms == 0] = 1.0
        R_norm = self.R_dev.multiply(1.0 / norms)
        sim = (R_norm.T @ R_norm).toarray().astype(np.float32)

        # Áp dụng shrinkage dựa trên số người dùng cùng đánh giá
        R_bin = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (u_idx, i_idx)), shape=(n_u, n_i))
        co_counts = (R_bin.T @ R_bin).toarray().astype(np.float32)
        if self.shrinkage > 0:
            sim *= co_counts / (co_counts + self.shrinkage)

        np.fill_diagonal(sim, 0.0)
        sim[sim < 0] = 0.0  # chỉ giữ tương đồng dương để dự đoán ổn định
        self.sim_matrix = sim
        return self

    def predict_pair(self, user_id: int, movie_id: int) -> float:
        u = self.user_to_idx.get(user_id)
        i = self.item_to_idx.get(movie_id)
        if u is None and i is None:
            return float(self.global_mean)
        if u is None:
            return float(np.clip(self.item_means[i], MIN_RATING, MAX_RATING))
        if i is None:
            return float(np.clip(self.user_means[u], MIN_RATING, MAX_RATING))

        row = self.R_dev.getrow(u)
        rated_items = row.indices
        rated_devs = row.data
        if len(rated_items) == 0:
            return float(self.user_means[u])

        sims = self.sim_matrix[i, rated_items]
        if len(sims) > self.k_neighbors:
            top_k = np.argpartition(sims, -self.k_neighbors)[-self.k_neighbors:]
            sims = sims[top_k]
            rated_devs = rated_devs[top_k]

        denom = float(np.sum(np.abs(sims)))
        if denom <= 1e-8:
            return float(np.clip(self.user_means[u], MIN_RATING, MAX_RATING))
        pred = self.user_means[u] + float(np.dot(sims, rated_devs)) / denom
        return float(np.clip(pred, MIN_RATING, MAX_RATING))

    def score_all_known_items(self, user_id: int) -> Tuple[np.ndarray, np.ndarray]:
        u = self.user_to_idx.get(user_id)
        if u is None:
            return self.known_movie_ids, self.item_means.astype(np.float32)

        row = self.R_dev.getrow(u)
        rated_items = row.indices
        rated_devs = row.data
        if len(rated_items) == 0:
            scores = np.full(len(self.known_movie_ids), self.user_means[u], dtype=np.float32)
            return self.known_movie_ids, scores

        sims_sub = self.sim_matrix[:, rated_items]  # (n_items, n_rated_u)
        if sims_sub.shape[1] > self.k_neighbors:
            # giữ top-k mỗi hàng
            idx_part = np.argpartition(sims_sub, -self.k_neighbors, axis=1)[:, -self.k_neighbors:]
            rows_ar = np.arange(sims_sub.shape[0])[:, None]
            top_sims = sims_sub[rows_ar, idx_part]
            top_devs = rated_devs[idx_part]
            numer = np.sum(top_sims * top_devs, axis=1)
            denom = np.sum(np.abs(top_sims), axis=1)
        else:
            numer = sims_sub @ rated_devs
            denom = np.sum(np.abs(sims_sub), axis=1)

        scores = np.where(denom > 1e-8, self.user_means[u] + numer / np.maximum(denom, 1e-8), self.user_means[u])
        scores = np.clip(scores, MIN_RATING, MAX_RATING).astype(np.float32)
        return self.known_movie_ids, scores
