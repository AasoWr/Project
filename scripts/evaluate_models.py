"""
Script: evaluate_models.py
Giai đoạn 5, 6, 7 - Quy trình đánh giá chuẩn Train / Temporal Validation / Test:
  1. Tách tập Temporal Validation (20% cuối theo thời gian của mỗi user trong train_ratings.csv)
     để chọn tham số alpha tối ưu mà KHÔNG làm lộ dữ liệu tập Test.
  2. Huấn luyện lại toàn bộ mô hình trên full train_ratings.csv và đánh giá đúng 1 lần trên test_ratings.csv.
  3. Chạy lặp 5 random seeds (0, 7, 42, 123, 2026) cho BiasedSVD & Hybrid để kiểm chứng độ ổn định (Mean ± Std).

Lưu kết quả:
  - models/cf/biased_svd.pkl
  - reports/tables/hybrid_alpha_tuning.csv      (trên Temporal Validation)
  - reports/tables/multi_seed_stability.csv     (5 seeds trên Test)
  - reports/tables/evaluation_comparison.csv    (bảng so sánh tổng hợp trên Test)
  - reports/figures/model_comparison_ranking.png
  - reports/figures/model_comparison_error.png
  - reports/figures/hybrid_alpha_tuning.png
"""

from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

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

SEEDS = [0, 7, 42, 123, 2026]
METRIC_COLS = [
    "RMSE",
    "MAE",
    "ColdStart_RMSE",
    "Precision@5",
    "Recall@5",
    "NDCG@5",
    "Precision@10",
    "Recall@10",
    "NDCG@10",
    "HitRate@10",
    "Precision@20",
    "Recall@20",
    "NDCG@20",
]


def split_temporal_validation(train_df: pd.DataFrame, val_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chia train_df theo thời gian của từng user thành (sub_train, validation)."""
    sub_parts, val_parts = [], []
    for _, grp in train_df.groupby("userId", sort=False):
        grp_sorted = grp.sort_values("timestamp", kind="mergesort")
        n = len(grp_sorted)
        n_val = max(1, int(round(n * val_ratio))) if n >= 5 else 0
        if n_val > 0:
            sub_parts.append(grp_sorted.iloc[:-n_val])
            val_parts.append(grp_sorted.iloc[-n_val:])
        else:
            sub_parts.append(grp_sorted)
    sub_train = pd.concat(sub_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    return sub_train, val_df


def build_ranking_eval_data(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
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
    for uid, grp in eval_df.groupby("userId"):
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


def evaluate_single_model(
    mdl,
    kind: str,
    eval_df: pd.DataFrame,
    cold_mask: pd.Series,
    eval_users: List[int],
    cand_mids: np.ndarray,
    cand_tmdbs: np.ndarray,
    user_relevant: Dict[int, set],
    user_seen: Dict[int, set],
) -> Dict[str, float]:
    """Đánh giá đầy đủ RMSE/MAE, ColdStart_RMSE và Ranking@5/10/20 cho 1 mô hình."""
    y_true = eval_df["rating"].to_numpy()
    cold_np = cold_mask.to_numpy()
    y_pred = mdl.predict_ratings(eval_df)
    err_all = compute_rmse_mae(y_true, y_pred)
    err_cold = compute_rmse_mae(y_true[cold_np], y_pred[cold_np])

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
    res = {
        "RMSE": round(err_all["RMSE"], 4),
        "MAE": round(err_all["MAE"], 4),
        "ColdStart_RMSE": round(err_cold["RMSE"], 4),
    }
    for col in METRIC_COLS[3:]:
        res[col] = round(rank_res[col], 4)
    return res


def plot_results(df_res: pd.DataFrame, tuning_df: pd.DataFrame = None) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ Ranking metrics @10
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    metrics_cols = ["Precision@10", "Recall@10", "NDCG@10"]
    plot_df = df_res.set_index("Model")[metrics_cols]
    plot_df.plot(kind="bar", ax=ax, rot=15, width=0.72)
    ymax_rank = float(plot_df.max().max()) * 1.24
    ax.set_ylim(0, max(0.055, ymax_rank))
    ax.set_title("So sánh hiệu năng xếp hạng Top-10 giữa các mô hình (Test)", pad=28, fontweight="bold")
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
    ax.set_title("So sánh sai số dự đoán điểm đánh giá (RMSE / MAE trên Test)", pad=28, fontweight="bold")
    ax.set_ylabel("Sai số (thấp hơn là tốt hơn)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_error.png", dpi=160)
    plt.close(fig)

    # 3. Biểu đồ Tuning alpha trên Temporal Validation
    if tuning_df is not None and not tuning_df.empty:
        fig, ax1 = plt.subplots(figsize=(9, 4.6))
        alphas = tuning_df["alpha"].to_numpy()
        ndcg = tuning_df["NDCG@10"].to_numpy()
        rmse = tuning_df["RMSE"].to_numpy()

        l1 = ax1.plot(alphas, ndcg, marker="o", linewidth=2.2, color="#16a34a", label="NDCG@10 (trái, cao hơn tốt hơn)")
        ax1.set_xlabel("Trọng số α (0.0 = Thuần E5, 1.0 = Thuần BiasedSVD)")
        ax1.set_ylabel("NDCG@10", color="#16a34a")
        ax1.tick_params(axis="y", labelcolor="#16a34a")
        ax1.set_ylim(0, max(ndcg) * 1.25)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        l2 = ax2.plot(alphas, rmse, marker="s", linestyle="--", linewidth=2.0, color="#2563eb", label="RMSE (phải, thấp hơn tốt hơn)")
        ax2.set_ylabel("RMSE", color="#2563eb")
        ax2.tick_params(axis="y", labelcolor="#2563eb")
        ax2.set_ylim(min(rmse) * 0.98, max(rmse) * 1.02)

        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
        plt.title("Ảnh hưởng của trọng số α trên tập Temporal Validation", pad=28, fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "hybrid_alpha_tuning.png", dpi=160)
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

    # ── GIAI ĐOẠN A: TEMPORAL VALIDATION ĐỂ CHỌN ALPHA (KHÔNG LỘ TEST) ─────────
    print("\n2. Tách Temporal Validation (20% cuối của Train theo user) để chọn alpha ...")
    sub_train_df, val_df = split_temporal_validation(train_df, val_ratio=0.2)
    val_eval = val_df[val_df["tmdbId"].astype(int).isin(valid_tmdb_ids)].copy()
    sub_train_items = set(sub_train_df["movieId"].astype(int).unique())
    val_cold_mask = ~val_eval["movieId"].astype(int).isin(sub_train_items)
    print(f"   Sub-train: {len(sub_train_df):,} | Val eval: {len(val_eval):,} (cold-start: {int(val_cold_mask.sum()):,})")

    svd_val = BiasedSVDCF(n_factors=24, reg=0.15, reg_bias=10.0, n_epochs=15, seed=42).fit(sub_train_df)
    cb_val = ContentBasedE5Recommender(embeddings, id_to_row, links_df, k_neighbors=20).fit(sub_train_df)
    val_mids, val_tmdbs, val_rel, val_seen = build_ranking_eval_data(
        sub_train_df, val_eval, valid_tmdb_ids, links_df
    )
    val_users = sorted(val_rel.keys())
    print(f"   Số user đánh giá trên Validation: {len(val_users)}")

    tuning_rows = []
    for alpha in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        hyb = HybridRecommender(svd_val, cb_val, alpha=alpha)
        res = evaluate_single_model(
            hyb, "hybrid", val_eval, val_cold_mask, val_users, val_mids, val_tmdbs, val_rel, val_seen
        )
        row = {"alpha": alpha, **res}
        tuning_rows.append(row)
        print(
            f"   [VAL] alpha={alpha:.1f} | RMSE={row['RMSE']:.4f} | ColdRMSE={row['ColdStart_RMSE']:.4f} | "
            f"P@10={row['Precision@10']:.4f} | R@10={row['Recall@10']:.4f} | NDCG@10={row['NDCG@10']:.4f}"
        )

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(TABLES_DIR / "hybrid_alpha_tuning.csv", index=False)

    hyb_only = tuning_df[(tuning_df["alpha"] > 0.0) & (tuning_df["alpha"] < 1.0)]
    best_alpha = float(hyb_only.loc[hyb_only["NDCG@10"].idxmax(), "alpha"])
    print(f"\n   ==> Chọn alpha tối ưu từ Temporal Validation: {best_alpha:.2f}")

    # ── GIAI ĐOẠN B: HUẤN LUYỆN FULL TRAIN & ĐÁNH GIÁ CUỐI CÙNG TRÊN TEST ───────
    test_eval = test_df[test_df["tmdbId"].astype(int).isin(valid_tmdb_ids)].copy()
    train_items = set(train_df["movieId"].astype(int).unique())
    cold_mask = ~test_eval["movieId"].astype(int).isin(train_items)
    print(f"\n3. Đánh giá cuối cùng trên Test: {len(test_eval):,} dòng (cold-start: {int(cold_mask.sum()):,})")

    cand_mids, cand_tmdbs, user_relevant, user_seen = build_ranking_eval_data(
        train_df, test_eval, valid_tmdb_ids, links_df
    )
    eval_users = sorted(user_relevant.keys())
    print(f"   Số user đánh giá Top-K trên Test: {len(eval_users)}")

    # Các mô hình tất định (chỉ cần chạy 1 lần)
    baseline = BiasBaselineCF().fit(train_df)
    item_knn = ItemKNNCF(k_neighbors=40, shrinkage=25.0).fit(train_df)
    cb_e5 = ContentBasedE5Recommender(embeddings, id_to_row, links_df, k_neighbors=20).fit(train_df)
    hybrid_knn = HybridRecommender(item_knn, cb_e5, alpha=best_alpha)

    det_models = [
        ("BiasBaseline", baseline, "cf"),
        ("ItemKNN", item_knn, "cf"),
        ("ContentBased-E5", cb_e5, "cb"),
        (f"Hybrid(ItemKNN+E5, a={best_alpha:.1f})", hybrid_knn, "hybrid"),
    ]
    det_results = {}
    for label, mdl, kind in det_models:
        det_results[label] = evaluate_single_model(
            mdl, kind, test_eval, cold_mask, eval_users, cand_mids, cand_tmdbs, user_relevant, user_seen
        )

    # ── ĐÁNH GIÁ 5 RANDOM SEEDS CHO BIASED-SVD & HYBRID ────────────────────────
    print(f"\n4. Chạy lặp {len(SEEDS)} seeds {SEEDS} cho BiasedSVD & Hybrid(BiasedSVD+E5, a={best_alpha:.1f}) ...")
    seed_rows = []
    svd_runs, hyb_runs = [], []

    for s in SEEDS:
        svd_s = BiasedSVDCF(n_factors=24, reg=0.15, reg_bias=10.0, n_epochs=15, seed=s).fit(train_df)
        if s == 42:
            svd_s.save(CF_MODELS_DIR / "biased_svd.pkl")
        hyb_s = HybridRecommender(svd_s, cb_e5, alpha=best_alpha)

        r_svd = evaluate_single_model(
            svd_s, "cf", test_eval, cold_mask, eval_users, cand_mids, cand_tmdbs, user_relevant, user_seen
        )
        r_hyb = evaluate_single_model(
            hyb_s, "hybrid", test_eval, cold_mask, eval_users, cand_mids, cand_tmdbs, user_relevant, user_seen
        )
        svd_runs.append(r_svd)
        hyb_runs.append(r_hyb)
        seed_rows.append({"Model": "BiasedSVD", "Seed": str(s), **r_svd})
        seed_rows.append({"Model": f"Hybrid(BiasedSVD+E5, a={best_alpha:.1f})", "Seed": str(s), **r_hyb})
        print(
            f"   seed={s:<4} | BiasedSVD NDCG@10={r_svd['NDCG@10']:.4f}, RMSE={r_svd['RMSE']:.4f}"
            f" | Hybrid NDCG@10={r_hyb['NDCG@10']:.4f}, RMSE={r_hyb['RMSE']:.4f}"
        )

    def _agg(rows: List[Dict[str, float]], name: str):
        df_sub = pd.DataFrame(rows)
        mean_d = {c: round(float(df_sub[c].mean()), 4) for c in METRIC_COLS}
        std_d = {c: round(float(df_sub[c].std(ddof=1)), 4) for c in METRIC_COLS}
        return (
            {"Model": name, "Seed": "mean", **mean_d},
            {"Model": name, "Seed": "std", **std_d},
            mean_d,
        )

    svd_mean_row, svd_std_row, svd_mean = _agg(svd_runs, "BiasedSVD")
    hyb_name = f"Hybrid(BiasedSVD+E5, a={best_alpha:.1f})"
    hyb_mean_row, hyb_std_row, hyb_mean = _agg(hyb_runs, hyb_name)
    seed_rows.extend([svd_mean_row, svd_std_row, hyb_mean_row, hyb_std_row])

    stability_df = pd.DataFrame(seed_rows)
    stability_df.to_csv(TABLES_DIR / "multi_seed_stability.csv", index=False)

    summary_rows = [
        {"Model": "BiasBaseline", **det_results["BiasBaseline"]},
        {"Model": "ItemKNN", **det_results["ItemKNN"]},
        {"Model": "BiasedSVD", **svd_mean},
        {"Model": "ContentBased-E5", **det_results["ContentBased-E5"]},
        {"Model": f"Hybrid(ItemKNN+E5, a={best_alpha:.1f})", **det_results[f"Hybrid(ItemKNN+E5, a={best_alpha:.1f})"]},
        {"Model": hyb_name, **hyb_mean},
    ]

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(TABLES_DIR / "evaluation_comparison.csv", index=False)
    plot_results(res_df, tuning_df)

    print("\n=== BẢNG KẾT QUẢ SO SÁNH TRÊN TẬP TEST (BiasedSVD & Hybrid là trung bình 5 seeds) ===")
    cols_show = ["Model", "RMSE", "MAE", "ColdStart_RMSE", "Precision@10", "Recall@10", "NDCG@10", "HitRate@10"]
    print(res_df[cols_show].to_string(index=False))
    print(f"\nHoàn tất đánh giá trong {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
