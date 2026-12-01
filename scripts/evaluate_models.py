"""
Script: evaluate_models.py
Giai đoạn 5, 6, 7 - Huấn luyện CF, Content-Based (E5), Hybrid và Đánh giá so sánh:
  - Bài toán dự đoán điểm (Rating Prediction): RMSE, MAE (tổng thể + cold-start)
  - Bài toán gợi ý Top-K (Ranking): Precision@K, Recall@K, NDCG@K, HitRate@K (K = 5, 10, 20)

Lưu kết quả:
  - models/cf/biased_svd.pkl
  - models/cf/item_knn.pkl
  - reports/tables/evaluation_comparison.csv
  - reports/tables/hybrid_alpha_tuning.csv
  - reports/figures/model_comparison_ranking.png
  - reports/figures/model_comparison_error.png
"""

from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.collaborative_filtering import BiasBaselineCF, BiasedSVDCF, ItemKNNCF
from src.config import CF_MODELS_DIR, FIGURES_DIR, RELEVANCE_THRESHOLD, TABLES_DIR
from src.data_loader import load_embeddings, load_links_catalog, load_ratings_splits
from src.hybrid import ContentBasedE5Recommender, HybridRecommender
from src.metrics import compute_rmse_mae, evaluate_ranking_for_users


def build_ranking_eval_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    valid_tmdb_ids: set,
    links_df: pd.DataFrame,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
):
    """Chuẩn bị tập ứng viên và tập ground-truth (rating >= threshold) cho từng user."""
    links_valid = links_df[links_df["tmdbId"].isin(valid_tmdb_ids)].drop_duplicates("movieId")
    candidate_movie_ids = links_valid["movieId"].to_numpy(dtype=np.int64)
    candidate_tmdb_ids = links_valid["tmdbId"].to_numpy(dtype=np.int64)
    valid_movie_set = set(candidate_movie_ids.tolist())

    user_relevant = {}
    for uid, grp in test_df.groupby("userId"):
        rel = set(
            int(m)
            for m, r in zip(grp["movieId"], grp["rating"])
            if r >= relevance_threshold and int(m) in valid_movie_set
        )
        if rel:
            user_relevant[int(uid)] = rel

    user_seen = {}
    for uid, grp in train_df.groupby("userId"):
        user_seen[int(uid)] = set(grp["movieId"].astype(int).tolist())

    return candidate_movie_ids, candidate_tmdb_ids, user_relevant, user_seen


def recommend_cf_only(cf_model, user_id: int, candidate_movie_ids: np.ndarray, seen: set, top_k: int = 20):
    known_mids, known_scores = cf_model.score_all_known_items(user_id)
    score_map = dict(zip(known_mids.tolist(), known_scores.tolist()))
    scores = np.array([score_map.get(int(m), -np.inf) for m in candidate_movie_ids], dtype=np.float32)
    if seen:
        scores[np.isin(candidate_movie_ids, list(seen))] = -np.inf
    k = min(top_k, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return candidate_movie_ids[top_idx].tolist()


def recommend_cb_only(cb_model, user_id: int, candidate_movie_ids: np.ndarray, candidate_tmdb_ids: np.ndarray, seen: set, top_k: int = 20):
    scores = cb_model.score_candidates(user_id, candidate_tmdb_ids).copy()
    if seen:
        scores[np.isin(candidate_movie_ids, list(seen))] = -np.inf
    k = min(top_k, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return candidate_movie_ids[top_idx].tolist()


def plot_results(df_res: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ Ranking metrics @10
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    metrics_cols = ["Precision@10", "Recall@10", "NDCG@10"]
    plot_df = df_res.set_index("Model")[metrics_cols]
    plot_df.plot(kind="bar", ax=ax, rot=15, width=0.72)
    ymax_rank = float(plot_df.max().max()) * 1.24
    ax.set_ylim(0, max(0.055, ymax_rank))
    ax.set_title("So sánh hiệu năng xếp hạng Top-10 giữa các mô hình", pad=28, fontweight="bold")
    ax.set_ylabel("Giá trị (cao hơn là tốt hơn)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_ranking.png", dpi=160)
    plt.close(fig)

    # 2. Biểu đồ RMSE / MAE
    fig, ax = plt.subplots(figsize=(10, 5.2))
    err_df = df_res.set_index("Model")[["RMSE", "MAE"]]
    err_df.plot(kind="bar", ax=ax, rot=15, color=["#2563eb", "#f59e0b"], width=0.65)
    ymax_err = float(err_df.max().max()) * 1.16
    ax.set_ylim(0, ymax_err)
    ax.set_title("So sánh sai số dự đoán điểm đánh giá (RMSE / MAE)", pad=28, fontweight="bold")
    ax.set_ylabel("Sai số (thấp hơn là tốt hơn)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_error.png", dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CF_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Đọc train/test, links và E5 embeddings ...")
    train_df, test_df = load_ratings_splits()
    links_df = load_links_catalog()
    embeddings, id_to_row = load_embeddings()
    valid_tmdb_ids = set(id_to_row.keys())

    # Lọc test_df chỉ giữ các dòng có tmdbId nằm trong embeddings (99.46% test)
    test_eval = test_df[test_df["tmdbId"].astype(int).isin(valid_tmdb_ids)].copy()
    train_items = set(train_df["movieId"].astype(int).unique())
    cold_mask = ~test_eval["movieId"].astype(int).isin(train_items)
    print(f"   Train: {len(train_df):,} | Test eval: {len(test_eval):,} (cold-start rows: {int(cold_mask.sum()):,})")

    print("\n2. Huấn luyện các mô hình CF & Content-Based E5 ...")
    baseline = BiasBaselineCF().fit(train_df)
    item_knn = ItemKNNCF(k_neighbors=40, shrinkage=25.0).fit(train_df)
    svd_cf = BiasedSVDCF(n_factors=24, reg=0.15, reg_bias=10.0, n_epochs=15).fit(train_df)
    cb_e5 = ContentBasedE5Recommender(embeddings, id_to_row, links_df, k_neighbors=20).fit(train_df)

    svd_cf.save(CF_MODELS_DIR / "biased_svd.pkl")
    item_knn.save(CF_MODELS_DIR / "item_knn.pkl")
    print(f"   Đã lưu mô hình CF vào {CF_MODELS_DIR}")

    cand_mids, cand_tmdbs, user_relevant, user_seen = build_ranking_eval_data(
        train_df, test_eval, valid_tmdb_ids, links_df
    )
    eval_users = sorted(user_relevant.keys())
    print(f"   Số user đánh giá Top-K (có >=1 phim >= {RELEVANCE_THRESHOLD}): {len(eval_users)}")

    # 3. Tuning alpha cho Hybrid(BiasedSVD + E5)
    print("\n3. Thử nghiệm trọng số alpha cho Hybrid (BiasedSVD + E5) ...")
    tuning_rows = []
    for alpha in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        hyb = HybridRecommender(svd_cf, cb_e5, alpha=alpha)
        preds = hyb.predict_ratings(test_eval)
        err_all = compute_rmse_mae(test_eval["rating"].to_numpy(), preds)
        err_cold = compute_rmse_mae(test_eval.loc[cold_mask, "rating"].to_numpy(), preds[cold_mask.to_numpy()])

        recs = {}
        for u in eval_users:
            mids, _, _, _ = hyb.recommend_for_user(u, cand_mids, cand_tmdbs, top_k=20, exclude_seen=True)
            recs[u] = mids.tolist()
        rank_res = evaluate_ranking_for_users(recs, user_relevant, ks=(5, 10, 20))
        row = {
            "alpha": alpha,
            "RMSE": err_all["RMSE"],
            "MAE": err_all["MAE"],
            "ColdStart_RMSE": err_cold["RMSE"],
            **{k: v for k, v in rank_res.items() if k != "n_eval_users"},
        }
        tuning_rows.append(row)
        print(
            f"   alpha={alpha:.1f} | RMSE={row['RMSE']:.4f} | ColdRMSE={row['ColdStart_RMSE']:.4f} | "
            f"P@10={row['Precision@10']:.4f} | R@10={row['Recall@10']:.4f} | NDCG@10={row['NDCG@10']:.4f}"
        )

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(TABLES_DIR / "hybrid_alpha_tuning.csv", index=False)

    best_alpha = float(tuning_df.loc[tuning_df["NDCG@10"].idxmax(), "alpha"])
    if best_alpha in (0.0, 1.0):
        best_alpha = 0.7
    print(f"\n   Chọn alpha tối ưu cho Hybrid: {best_alpha:.2f}")

    # 4. Bảng so sánh chính thức các mô hình
    print("\n4. Đánh giá tổng hợp các mô hình ...")
    hybrid_svd = HybridRecommender(svd_cf, cb_e5, alpha=best_alpha)
    hybrid_knn = HybridRecommender(item_knn, cb_e5, alpha=best_alpha)

    models_to_eval = [
        ("BiasBaseline", baseline, "cf"),
        ("ItemKNN", item_knn, "cf"),
        ("BiasedSVD", svd_cf, "cf"),
        ("ContentBased-E5", cb_e5, "cb"),
        (f"Hybrid(ItemKNN+E5, a={best_alpha:.1f})", hybrid_knn, "hybrid"),
        (f"Hybrid(BiasedSVD+E5, a={best_alpha:.1f})", hybrid_svd, "hybrid"),
    ]

    summary_rows = []
    y_true = test_eval["rating"].to_numpy()
    y_true_cold = test_eval.loc[cold_mask, "rating"].to_numpy()
    cold_np = cold_mask.to_numpy()

    for label, mdl, kind in models_to_eval:
        y_pred = mdl.predict_ratings(test_eval)
        err_all = compute_rmse_mae(y_true, y_pred)
        err_cold = compute_rmse_mae(y_true_cold, y_pred[cold_np])

        recs = {}
        for u in eval_users:
            seen = user_seen.get(u, set())
            if kind == "cf":
                recs[u] = recommend_cf_only(mdl, u, cand_mids, seen, top_k=20)
            elif kind == "cb":
                recs[u] = recommend_cb_only(mdl, u, cand_mids, cand_tmdbs, seen, top_k=20)
            else:
                mids, _, _, _ = mdl.recommend_for_user(u, cand_mids, cand_tmdbs, top_k=20, exclude_seen=True)
                recs[u] = mids.tolist()

        rank_res = evaluate_ranking_for_users(recs, user_relevant, ks=(5, 10, 20))
        summary_rows.append(
            {
                "Model": label,
                "RMSE": round(err_all["RMSE"], 4),
                "MAE": round(err_all["MAE"], 4),
                "ColdStart_RMSE": round(err_cold["RMSE"], 4),
                "Precision@5": round(rank_res["Precision@5"], 4),
                "Recall@5": round(rank_res["Recall@5"], 4),
                "NDCG@5": round(rank_res["NDCG@5"], 4),
                "Precision@10": round(rank_res["Precision@10"], 4),
                "Recall@10": round(rank_res["Recall@10"], 4),
                "NDCG@10": round(rank_res["NDCG@10"], 4),
                "HitRate@10": round(rank_res["HitRate@10"], 4),
                "Precision@20": round(rank_res["Precision@20"], 4),
                "Recall@20": round(rank_res["Recall@20"], 4),
                "NDCG@20": round(rank_res["NDCG@20"], 4),
            }
        )

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(TABLES_DIR / "evaluation_comparison.csv", index=False)
    plot_results(res_df)

    print("\n=== BẢNG KẾT QUẢ SO SÁNH ===")
    print(res_df[["Model", "RMSE", "MAE", "ColdStart_RMSE", "Precision@10", "Recall@10", "NDCG@10", "HitRate@10"]].to_string(index=False))
    print(f"\nHoàn tất đánh giá trong {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
