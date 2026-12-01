"""
Giai đoạn 7: Các độ đo đánh giá hệ thống gợi ý phim
  - Độ chính xác dự đoán điểm (Rating Prediction): RMSE, MAE
  - Độ chính xác xếp hạng Top-K (Ranking): Precision@K, Recall@K, NDCG@K, HitRate@K
"""

from typing import Dict, Iterable, List, Sequence, Set

import numpy as np


def compute_rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính RMSE và MAE giữa điểm thật và điểm dự đoán."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_true - y_pred
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
    }


def precision_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / float(k)


def recall_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / float(len(relevant))


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    dcg = 0.0
    for rank, item in enumerate(top_k):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 2.0)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 2.0) for rank in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def hit_rate_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


def evaluate_ranking_for_users(
    user_recommendations: Dict[int, List[int]],
    user_relevant_items: Dict[int, Set[int]],
    ks: Iterable[int] = (5, 10, 20),
) -> Dict[str, float]:
    """
    Tính trung bình Precision@K, Recall@K, NDCG@K, HitRate@K trên các user
    có ít nhất 1 phim phù hợp (relevant) trong tập test.
    """
    ks = list(ks)
    eval_users = [u for u, rel in user_relevant_items.items() if len(rel) > 0 and u in user_recommendations]
    results: Dict[str, float] = {"n_eval_users": float(len(eval_users))}

    for k in ks:
        precs, recs, ndcgs, hrs = [], [], [], []
        for u in eval_users:
            rec = user_recommendations[u]
            rel = user_relevant_items[u]
            precs.append(precision_at_k(rec, rel, k))
            recs.append(recall_at_k(rec, rel, k))
            ndcgs.append(ndcg_at_k(rec, rel, k))
            hrs.append(hit_rate_at_k(rec, rel, k))
        results[f"Precision@{k}"] = float(np.mean(precs)) if precs else 0.0
        results[f"Recall@{k}"] = float(np.mean(recs)) if recs else 0.0
        results[f"NDCG@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0
        results[f"HitRate@{k}"] = float(np.mean(hrs)) if hrs else 0.0

    return results
