"""
Backend API + Static Web Server (Starlette + Uvicorn)
Chạy: python server.py
Truy cập: http://127.0.0.1:8000
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.collaborative_filtering import BiasedSVDCF
from src.config import CF_MODELS_DIR, FIGURES_DIR, TABLES_DIR
from src.data_loader import load_embeddings, load_links_catalog, load_movies_content, load_ratings_splits
from src.hybrid import ContentBasedE5Recommender, HybridRecommender
from src.semantic_search import SemanticMovieSearcher
from src import user_db

WEB_DIR = PROJECT_DIR / "web"

# Trạng thái toàn cục được nạp một lần khi khởi động server
STATE: Dict[str, Any] = {}


def _clean_movie_record(row: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    release_date = str(row.get("release_date") or "")
    poster_url = row.get("poster_url")
    if pd.isna(poster_url):
        poster_url = None
    record = {
        "id": int(row["id"]),
        "title": str(row.get("title") or ""),
        "original_title": str(row.get("original_title") or ""),
        "original_language": str(row.get("original_language") or ""),
        "release_date": release_date,
        "year": release_date[:4] if len(release_date) >= 4 else "",
        "genres_text": str(row.get("genres_text") or ""),
        "keywords_text": str(row.get("keywords_text") or ""),
        "overview": str(row.get("overview") or ""),
        "tagline": str(row.get("tagline") or ""),
        "poster_url": poster_url,
        "vote_average": round(float(row.get("vote_average") or 0.0), 1),
        "vote_count": int(row.get("vote_count") or 0),
    }
    if extra:
        record.update(extra)
    return record


def init_system() -> None:
    if STATE.get("ready"):
        return
    movies = load_movies_content()
    train_df, test_df = load_ratings_splits()
    links_df = load_links_catalog()
    embeddings, id_to_row = load_embeddings()

    searcher = SemanticMovieSearcher(movies=movies, embeddings=embeddings, id_to_row=id_to_row)
    cb_model = ContentBasedE5Recommender(embeddings=embeddings, id_to_row=id_to_row, links_df=links_df).fit(train_df)

    # Nạp hồ sơ các tài khoản tự tạo từ SQLite để cá nhân hóa ngay khi khởi động
    user_db.init_db()
    for acc_id, acc_ratings in user_db.get_all_accounts_ratings().items():
        cb_model.update_user_from_tmdb_ratings(
            user_id=user_db.to_virtual_user_id(acc_id),
            tmdb_ids=[int(r["tmdbId"]) for r in acc_ratings],
            ratings=[float(r["rating"]) for r in acc_ratings],
        )

    svd_path = CF_MODELS_DIR / "biased_svd.pkl"
    if svd_path.exists():
        cf_model = BiasedSVDCF.load(svd_path)
    else:
        cf_model = BiasedSVDCF(n_factors=24, reg=0.15, reg_bias=10.0, n_epochs=15).fit(train_df)

    valid_links = links_df[links_df["tmdbId"].isin(id_to_row.keys())].drop_duplicates("movieId")
    cand_mids = valid_links["movieId"].to_numpy(dtype=np.int64)
    cand_tmdbs = valid_links["tmdbId"].to_numpy(dtype=np.int64)
    mid_to_tmdb = dict(zip(links_df["movieId"].astype(int), links_df["tmdbId"].astype(int)))

    genres = sorted({g.strip() for gs in searcher.movies["genres_text"] for g in gs.split(",") if g.strip()})
    languages = searcher.movies["original_language"].fillna("").value_counts().head(15).index.tolist()
    users = sorted(train_df["userId"].astype(int).unique().tolist())

    STATE.update(
        {
            "ready": True,
            "movies": searcher.movies,
            "movie_lookup": searcher.movies.set_index("id"),
            "train_df": train_df,
            "test_df": test_df,
            "links_df": links_df,
            "searcher": searcher,
            "cb_model": cb_model,
            "cf_model": cf_model,
            "cand_mids": cand_mids,
            "cand_tmdbs": cand_tmdbs,
            "mid_to_tmdb": mid_to_tmdb,
            "known_cf_items": set(cf_model.item_to_idx.keys()),
            "genres": genres,
            "languages": [l for l in languages if l],
            "users": users,
        }
    )


async def api_health(request: Request) -> JSONResponse:
    init_system()
    return JSONResponse(
        {
            "status": "ok",
            "n_movies_indexed": int(len(STATE["movies"])),
            "n_users": int(len(STATE["users"])),
            "n_train_ratings": int(len(STATE["train_df"])),
        }
    )


async def api_meta(request: Request) -> JSONResponse:
    init_system()
    return JSONResponse(
        {
            "genres": STATE["genres"],
            "languages": STATE["languages"],
            "users": STATE["users"],
            "accounts": user_db.list_accounts(),
            "n_movies_indexed": int(len(STATE["movies"])),
            "n_train_ratings": int(len(STATE["train_df"])),
            "n_test_ratings": int(len(STATE["test_df"])),
        }
    )


async def api_search(request: Request) -> JSONResponse:
    init_system()
    params = request.query_params
    query = (params.get("q") or "").strip()
    if not query:
        return JSONResponse({"error": "Thiếu tham số truy vấn 'q'."}, status_code=400)

    top_k = min(max(int(params.get("top_k", 12)), 1), 40)
    genre_raw = (params.get("genre") or "").strip()
    genres = [g.strip() for g in genre_raw.split(",") if g.strip()] if genre_raw else None
    language = (params.get("lang") or "").strip() or None
    min_votes = max(int(params.get("min_votes", 0)), 0)
    user_id_raw = (params.get("user_id") or "").strip()
    user_id = int(user_id_raw) if user_id_raw else None

    searcher: SemanticMovieSearcher = STATE["searcher"]
    cb_model: ContentBasedE5Recommender = STATE["cb_model"]

    res = searcher.search(
        query=query,
        top_k=max(top_k * 3, 36) if user_id is not None else top_k,
        genres=genres,
        language=language,
        min_vote_count=min_votes,
    )

    if user_id is not None and not res.empty:
        cb_scores = cb_model.score_candidates(user_id, res["id"].to_numpy(dtype=np.int64))
        res = res.copy()
        res["user_affinity"] = cb_scores
        res["final_score"] = 0.75 * res["semantic_score"] + 0.25 * res["user_affinity"]
        res = res.sort_values("final_score", ascending=False).head(top_k)

    items = []
    for _, row in res.head(top_k).iterrows():
        extra = {"semantic_score": round(float(row["semantic_score"]), 4)}
        if "final_score" in row:
            extra["final_score"] = round(float(row["final_score"]), 4)
            extra["user_affinity"] = round(float(row["user_affinity"]), 4)
        items.append(_clean_movie_record(row.to_dict(), extra))

    return JSONResponse({"query": query, "personalized_user": user_id, "count": len(items), "items": items})


async def api_recommend(request: Request) -> JSONResponse:
    init_system()
    params = request.query_params
    user_id = int(params.get("user_id", STATE["users"][0]))
    alpha = float(params.get("alpha", 0.7))
    alpha = min(max(alpha, 0.0), 1.0)
    top_k = min(max(int(params.get("top_k", 12)), 1), 40)

    hybrid = HybridRecommender(cf_model=STATE["cf_model"], cb_model=STATE["cb_model"], alpha=alpha)
    rec_mids, hyb_scores, cf_scores, cb_scores = hybrid.recommend_for_user(
        user_id=user_id,
        candidate_movie_ids=STATE["cand_mids"],
        candidate_tmdb_ids=STATE["cand_tmdbs"],
        top_k=top_k,
        exclude_seen=True,
    )

    lookup: pd.DataFrame = STATE["movie_lookup"]
    mid_to_tmdb = STATE["mid_to_tmdb"]
    known_cf = STATE["known_cf_items"]

    items: List[Dict[str, Any]] = []
    for m, hs, cfs, cbs in zip(rec_mids, hyb_scores, cf_scores, cb_scores):
        tmdb_id = mid_to_tmdb.get(int(m))
        if tmdb_id is not None and tmdb_id in lookup.index:
            row = lookup.loc[tmdb_id].to_dict()
            row["id"] = tmdb_id
            extra = {
                "movieId": int(m),
                "hybrid_score": round(float(hs), 4),
                "cf_score": round(float(cfs), 4),
                "cb_score": round(float(cbs), 4),
                "is_cold_start": int(m) not in known_cf,
            }
            items.append(_clean_movie_record(row, extra))

    account_id = user_db.from_virtual_user_id(user_id)
    if account_id is not None:
        all_acc_ratings = user_db.get_account_ratings(account_id)
        history = all_acc_ratings[:12]
        total_interactions = len(all_acc_ratings)
        is_custom = True
    else:
        train_df: pd.DataFrame = STATE["train_df"]
        hist_df = (
            train_df[train_df["userId"] == user_id]
            .sort_values(["rating", "timestamp"], ascending=[False, False])
            .head(12)
        )
        history = [
            {
                "movieId": int(r["movieId"]),
                "tmdbId": int(r["tmdbId"]),
                "title": str(r["title"]),
                "genres_text": str(r["genres_text"]),
                "rating": float(r["rating"]),
            }
            for _, r in hist_df.iterrows()
        ]
        total_interactions = int((train_df["userId"] == user_id).sum())
        is_custom = False

    return JSONResponse(
        {
            "user_id": user_id,
            "alpha": alpha,
            "is_custom_account": is_custom,
            "needs_onboarding": is_custom and total_interactions == 0,
            "total_train_interactions": total_interactions,
            "history": history,
            "items": items,
        }
    )


async def api_auth_register(request: Request) -> JSONResponse:
    init_system()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Dữ liệu JSON không hợp lệ."}, status_code=400)
    try:
        account = user_db.create_account(
            username=body.get("username", ""),
            password=body.get("password", ""),
            display_name=body.get("display_name", ""),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"account": account}, status_code=201)


async def api_auth_login(request: Request) -> JSONResponse:
    init_system()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Dữ liệu JSON không hợp lệ."}, status_code=400)
    account = user_db.authenticate_account(
        username=body.get("username", ""),
        password=body.get("password", ""),
    )
    if account is None:
        return JSONResponse({"error": "Sai tên đăng nhập hoặc mật khẩu."}, status_code=401)
    return JSONResponse({"account": account})


async def api_accounts_list(request: Request) -> JSONResponse:
    init_system()
    return JSONResponse({"accounts": user_db.list_accounts()})


async def api_user_ratings(request: Request) -> JSONResponse:
    init_system()
    user_id = int(request.query_params.get("user_id", 0))
    account_id = user_db.from_virtual_user_id(user_id)
    if account_id is not None:
        ratings = user_db.get_account_ratings(account_id)
        return JSONResponse({"user_id": user_id, "is_custom_account": True, "ratings": ratings})
    train_df: pd.DataFrame = STATE["train_df"]
    sub = train_df[train_df["userId"] == user_id].sort_values("timestamp", ascending=False)
    ratings = [
        {"tmdbId": int(r["tmdbId"]), "movieId": int(r["movieId"]), "rating": float(r["rating"])}
        for _, r in sub.iterrows()
    ]
    return JSONResponse({"user_id": user_id, "is_custom_account": False, "ratings": ratings})


async def api_rate(request: Request) -> JSONResponse:
    init_system()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Dữ liệu JSON không hợp lệ."}, status_code=400)

    try:
        account_id = int(body["account_id"])
        tmdb_id = int(body["tmdb_id"])
        rating = float(body["rating"])
    except (KeyError, TypeError, ValueError):
        return JSONResponse({"error": "Thiếu hoặc sai định dạng account_id / tmdb_id / rating."}, status_code=400)

    lookup: pd.DataFrame = STATE["movie_lookup"]
    if tmdb_id not in lookup.index:
        return JSONResponse({"error": f"Không tìm thấy phim tmdb_id={tmdb_id}."}, status_code=404)

    row = lookup.loc[tmdb_id]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    title = str(row.get("title") or "")
    genres_text = str(row.get("genres_text") or "")

    cb_model: ContentBasedE5Recommender = STATE["cb_model"]
    movie_id = cb_model.tmdb_to_movie.get(tmdb_id)

    try:
        saved = user_db.upsert_rating(
            account_id=account_id,
            tmdb_id=tmdb_id,
            movie_id=movie_id,
            title=title,
            genres_text=genres_text,
            rating=rating,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    # Cập nhật tức thì hồ sơ vector E5 của tài khoản trong RAM
    all_acc_ratings = user_db.get_account_ratings(account_id)
    virtual_uid = user_db.to_virtual_user_id(account_id)
    cb_model.update_user_from_tmdb_ratings(
        user_id=virtual_uid,
        tmdb_ids=[int(r["tmdbId"]) for r in all_acc_ratings],
        ratings=[float(r["rating"]) for r in all_acc_ratings],
    )

    return JSONResponse(
        {
            "ok": True,
            "saved": saved,
            "virtual_user_id": virtual_uid,
            "total_ratings": len(all_acc_ratings),
            "history": all_acc_ratings[:12],
        }
    )


async def api_similar(request: Request) -> JSONResponse:
    init_system()
    params = request.query_params
    tmdb_id_raw = params.get("tmdb_id")
    if not tmdb_id_raw:
        return JSONResponse({"error": "Thiếu tham số 'tmdb_id'."}, status_code=400)
    tmdb_id = int(tmdb_id_raw)
    top_k = min(max(int(params.get("top_k", 10)), 1), 30)

    searcher: SemanticMovieSearcher = STATE["searcher"]
    lookup: pd.DataFrame = STATE["movie_lookup"]
    if tmdb_id not in lookup.index:
        return JSONResponse({"error": f"Không tìm thấy phim tmdb_id={tmdb_id}."}, status_code=404)

    source_row = lookup.loc[tmdb_id].to_dict()
    source_row["id"] = tmdb_id
    sim_df = searcher.similar_movies(tmdb_id=tmdb_id, top_k=top_k)

    items = [
        _clean_movie_record(row.to_dict(), {"similarity_score": round(float(row["similarity_score"]), 4)})
        for _, row in sim_df.iterrows()
    ]
    return JSONResponse({"source": _clean_movie_record(source_row), "items": items})


async def api_movies_catalog(request: Request) -> JSONResponse:
    init_system()
    params = request.query_params
    q = (params.get("q") or "").strip().lower()
    limit = min(max(int(params.get("limit", 40)), 1), 100)

    movies: pd.DataFrame = STATE["movies"]
    if q:
        mask = movies["title"].str.lower().str.contains(q, na=False, regex=False)
        sub = movies[mask].sort_values("vote_count", ascending=False).head(limit)
    else:
        sub = movies.sort_values("vote_count", ascending=False).head(limit)

    items = [_clean_movie_record(row.to_dict()) for _, row in sub.iterrows()]
    return JSONResponse({"items": items})


async def api_evaluation(request: Request) -> JSONResponse:
    eval_csv = TABLES_DIR / "evaluation_comparison.csv"
    tune_csv = TABLES_DIR / "hybrid_alpha_tuning.csv"
    seed_csv = TABLES_DIR / "multi_seed_stability.csv"

    def _read_records(path: Path):
        if not path.exists():
            return []
        df = pd.read_csv(path)
        return df.where(pd.notna(df), "").to_dict("records")

    comparison = _read_records(eval_csv)
    tuning = _read_records(tune_csv)
    multi_seed = _read_records(seed_csv)
    figures = []
    for fname, title in [
        ("model_comparison_ranking.png", "So sánh chỉ số xếp hạng Top-10 (Test)"),
        ("model_comparison_error.png", "So sánh sai số RMSE & MAE (Test)"),
        ("hybrid_alpha_tuning.png", "Ảnh hưởng của trọng số α (Temporal Validation)"),
    ]:
        if (FIGURES_DIR / fname).exists():
            figures.append({"url": f"/figures/{fname}", "title": title})

    return JSONResponse({"comparison": comparison, "tuning": tuning, "multi_seed": multi_seed, "figures": figures})


async def homepage(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


routes = [
    Route("/", homepage),
    Route("/api/health", api_health),
    Route("/api/meta", api_meta),
    Route("/api/accounts", api_accounts_list),
    Route("/api/auth/register", api_auth_register, methods=["POST"]),
    Route("/api/auth/login", api_auth_login, methods=["POST"]),
    Route("/api/user/ratings", api_user_ratings),
    Route("/api/rate", api_rate, methods=["POST"]),
    Route("/api/search", api_search),
    Route("/api/recommend", api_recommend),
    Route("/api/similar", api_similar),
    Route("/api/movies", api_movies_catalog),
    Route("/api/evaluation", api_evaluation),
    Mount("/figures", app=StaticFiles(directory=str(FIGURES_DIR)), name="figures"),
    Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    init_system()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
