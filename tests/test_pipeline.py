"""
Kiểm thử đơn vị cho các module trong src/:
  - Độ đo đánh giá (RMSE, MAE, Precision@K, Recall@K, NDCG@K)
  - Mô hình Collaborative Filtering (BiasBaselineCF, ItemKNNCF, BiasedSVDCF)
  - Mô hình ContentBasedE5 & Hybrid (bao gồm xử lý cold-start item)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.collaborative_filtering import BiasBaselineCF, BiasedSVDCF, ItemKNNCF
from src.hybrid import ContentBasedE5Recommender, HybridRecommender
from src.metrics import compute_rmse_mae, evaluate_ranking_for_users, ndcg_at_k, precision_at_k, recall_at_k


def _make_synthetic_data():
    train = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "movieId": [10, 20, 30, 10, 20, 40, 20, 30, 40],
            "tmdbId": [100, 200, 300, 100, 200, 400, 200, 300, 400],
            "rating": [5.0, 4.0, 2.0, 4.5, 4.0, 1.5, 3.0, 5.0, 2.5],
        }
    )
    links = pd.DataFrame(
        {
            "movieId": [10, 20, 30, 40, 50],
            "imdbId": [1, 2, 3, 4, 5],
            "tmdbId": [100, 200, 300, 400, 500],  # 500 là cold-start item
        }
    )
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(5, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    id_to_row = {100: 0, 200: 1, 300: 2, 400: 3, 500: 4}
    return train, links, emb, id_to_row


def test_metrics_calculations():
    err = compute_rmse_mae(np.array([4.0, 2.0]), np.array([3.0, 3.0]))
    assert np.isclose(err["RMSE"], 1.0)
    assert np.isclose(err["MAE"], 1.0)

    rec = [1, 2, 3, 4, 5]
    rel = {2, 5, 9}
    assert np.isclose(precision_at_k(rec, rel, 5), 2 / 5)
    assert np.isclose(recall_at_k(rec, rel, 5), 2 / 3)
    assert 0.0 < ndcg_at_k(rec, rel, 5) < 1.0

    summary = evaluate_ranking_for_users({1: rec}, {1: rel}, ks=(5,))
    assert summary["n_eval_users"] == 1.0
    assert np.isclose(summary["Precision@5"], 0.4)


def test_cf_models_fit_and_predict():
    train, _, _, _ = _make_synthetic_data()
    for model in (
        BiasBaselineCF(n_iters=5),
        ItemKNNCF(k_neighbors=2, shrinkage=1.0),
        BiasedSVDCF(n_factors=4, n_epochs=5),
    ):
        model.fit(train)
        preds = model.predict_ratings(train)
        assert preds.shape == (len(train),)
        assert np.all((preds >= 0.5) & (preds <= 5.0))
        mids, scores = model.score_all_known_items(1)
        assert len(mids) == 4
        assert len(scores) == 4


def test_hybrid_cold_start_fallback():
    train, links, emb, id_to_row = _make_synthetic_data()
    cf = BiasedSVDCF(n_factors=4, n_epochs=5).fit(train)
    cb = ContentBasedE5Recommender(emb, id_to_row, links).fit(train)
    hybrid = HybridRecommender(cf, cb, alpha=0.7)

    # Cold-start test row (movieId=50 chưa có trong train)
    test_cold = pd.DataFrame({"userId": [1], "movieId": [50], "tmdbId": [500], "rating": [4.0]})
    preds = hybrid.predict_ratings(test_cold)
    assert preds.shape == (1,)
    assert 0.5 <= preds[0] <= 5.0

    cand_mids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    cand_tmdbs = np.array([100, 200, 300, 400, 500], dtype=np.int64)
    top_mids, hyb_scores, _, _ = hybrid.recommend_for_user(1, cand_mids, cand_tmdbs, top_k=2, exclude_seen=True)
    # User 1 đã xem 10, 20, 30 -> chỉ còn 40 và 50
    assert set(top_mids.tolist()) == {40, 50}
    assert np.all(np.isfinite(hyb_scores))
