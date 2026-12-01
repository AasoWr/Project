"""
Script: update_movies_content.py
Mục đích:
  1. Thêm cột poster_path, vote_average, vote_count từ raw metadata
  2. Lọc phim thiếu overview thực chất hoặc thiếu genres_text
  3. Lưu lại data/processed/movies_content.csv
"""

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW = PROJECT_DIR / "data" / "raw" / "archive"
PROCESSED = PROJECT_DIR / "data" / "processed"

PLACEHOLDER_PREFIXES = (
    "no overview",
    "no plot",
    "no description",
)

# ── 1. Đọc dữ liệu ───────────────────────────────────────────────
print("Đọc movies_content.csv ...")
movies = pd.read_csv(PROCESSED / "movies_content.csv", keep_default_na=False, na_values=[""])

print("Đọc movies_metadata.csv (raw) ...")
raw = pd.read_csv(RAW / "movies_metadata.csv", low_memory=False,
                  usecols=["id", "poster_path", "imdb_id", "vote_average", "vote_count"])

# ── 2. Chuẩn hóa id trong raw ────────────────────────────────────
raw["id"] = pd.to_numeric(raw["id"], errors="coerce")
raw = raw.dropna(subset=["id"]).copy()
raw["id"] = raw["id"].astype(int)
raw = raw.drop_duplicates(subset=["id"], keep="first")

# ── 3. Merge poster + vote info ──────────────────────────────────
print(f"Trước merge: {len(movies):,} phim")
movies = movies.merge(
    raw[["id", "poster_path", "imdb_id", "vote_average", "vote_count"]],
    on="id",
    how="left",
    validate="one_to_one",
)

n_poster = int(movies["poster_path"].notna().sum())
print(f"Có poster_path: {n_poster:,} / {len(movies):,} ({n_poster / len(movies):.2%})")

# Tạo full poster URL (giữ NaN nếu không có path)
def make_poster_url(path, size="w300"):
    if pd.isna(path) or not str(path).strip():
        return None
    return f"https://image.tmdb.org/t/p/{size}{path}"

movies["poster_url"] = movies["poster_path"].apply(make_poster_url)
movies["vote_average"] = pd.to_numeric(movies["vote_average"], errors="coerce")
movies["vote_count"]   = pd.to_numeric(movies["vote_count"],   errors="coerce").fillna(0).astype(int)

# ── 4. Lọc NaN / placeholder ─────────────────────────────────────
# Chuẩn hóa overview
movies["overview"] = movies["overview"].fillna("").astype(str).str.strip()
movies["genres_text"] = movies["genres_text"].fillna("").astype(str).str.strip()

# Điều kiện 1: overview có nội dung thực
has_real_overview = (
    movies["overview"].ne("") &
    ~movies["overview"].str.lower().str.startswith(PLACEHOLDER_PREFIXES)
)

# Điều kiện 2: genres_text không rỗng
has_genres = movies["genres_text"].ne("")

before = len(movies)
removed_overview = int((~has_real_overview).sum())
removed_genres   = int((has_real_overview & ~has_genres).sum())

movies_filtered = movies[has_real_overview & has_genres].copy()
after = len(movies_filtered)

print(f"\nLọc dữ liệu:")
print(f"  Bị loại vì overview trống / placeholder : {removed_overview:,}")
print(f"  Bị loại vì genres_text trống             : {removed_genres:,}")
print(f"  Trước: {before:,} → Sau: {after:,} (giữ lại {after/before:.2%})")

# ── 5. Kiểm tra tác động lên phim có rating ──────────────────────
ratings = pd.read_csv(PROCESSED / "ratings_dataset.csv", usecols=["tmdbId"])
rated_ids = set(ratings["tmdbId"].unique())
kept_rated = set(movies_filtered["id"]) & rated_ids
all_rated  = set(movies["id"]) & rated_ids
print(f"\nPhim có rating còn lại sau lọc: {len(kept_rated):,} / {len(all_rated):,} ({len(kept_rated)/len(all_rated):.2%})")

# ── 6. Sắp xếp cột & lưu ─────────────────────────────────────────
save_cols = [
    "id", "title", "original_title", "original_language", "release_date",
    "genres_text", "keywords_text", "overview", "tagline", "content_text",
    "imdb_id", "poster_path", "poster_url", "vote_average", "vote_count",
]
movies_filtered = movies_filtered[save_cols].reset_index(drop=True)

out_path = PROCESSED / "movies_content.csv"
movies_filtered.to_csv(out_path, index=False, encoding="utf-8-sig")
size_mb = out_path.stat().st_size / (1024 ** 2)
print(f"\nĐã lưu: {out_path}  ({after:,} dòng, {size_mb:.2f} MB)")
print("\nSample poster_url:")
print(movies_filtered[movies_filtered["poster_url"].notna()][["id", "title", "poster_url"]].head(5).to_string(index=False))
print("\nDone.")
