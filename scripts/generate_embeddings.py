"""
Script: generate_embeddings.py
Giai đoạn 3 - Tạo embedding bằng intfloat/multilingual-e5-small

Đầu vào : data/processed/movies_content.csv  (cột: id, content_text)
Đầu ra  :
  models/embeddings/movie_embeddings.npy     — ma trận (N, 384) float32
  models/embeddings/movie_id_index.json      — {tmdb_id (str): row_index (int)}
  models/embeddings/embedding_meta.json      — metadata (model, dim, N, timestamp)

Tối ưu CPU:
  - Sắp xếp văn bản theo độ dài trước khi chia batch (giảm padding thừa 3–4x)
  - Batch size = 32
  - Hỗ trợ --scope rated (8,976 phim có đánh giá) hoặc --scope all (42,162 phim)
  - Hỗ trợ checkpoint để tiếp tục nếu bị ngắt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# ── Cấu hình mặc định ─────────────────────────────────────────────────────────
MODEL_NAME = "intfloat/multilingual-e5-small"
E5_PREFIX = "passage: "
NORMALIZE = True

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "models" / "embeddings"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_PATH = OUT_DIR / "movie_embeddings.npy"
INDEX_PATH = OUT_DIR / "movie_id_index.json"
META_PATH = OUT_DIR / "embedding_meta.json"
CKPT_EMB = OUT_DIR / "_checkpoint_emb.npy"
CKPT_META = OUT_DIR / "_checkpoint_meta.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo embedding phim bằng Multilingual E5.")
    parser.add_argument(
        "--scope",
        choices=["rated", "all"],
        default="rated",
        help="'rated': 8,976 phim có đánh giá (nhanh, đủ cho CF/Hybrid/Eval); 'all': toàn bộ 42,162 phim.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Kích thước batch (mặc định 32).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch_size = args.batch_size

    # ── Đọc dữ liệu ───────────────────────────────────────────────────────────
    print(f"Đọc movies_content.csv (scope={args.scope}) ...")
    movies = pd.read_csv(
        PROCESSED / "movies_content.csv",
        keep_default_na=False,
        na_values=[""],
        usecols=["id", "content_text"],
    )
    movies["content_text"] = movies["content_text"].fillna("").astype(str).str.strip()
    movies = movies[movies["content_text"].ne("")].reset_index(drop=True)

    if args.scope == "rated":
        ratings = pd.read_csv(PROCESSED / "ratings_dataset.csv", usecols=["tmdbId"])
        rated_ids = set(ratings["tmdbId"].astype(int).unique())
        movies = movies[movies["id"].isin(rated_ids)].reset_index(drop=True)

    ids = movies["id"].tolist()
    texts = movies["content_text"].tolist()
    N = len(texts)
    print(f"Tổng số phim cần embed: {N:,}")

    # Sắp xếp theo độ dài để tối ưu padding khi encode trên CPU
    lengths = np.array([len(t) for t in texts])
    sort_order = np.argsort(lengths)
    inv_order = np.argsort(sort_order)
    sorted_texts = [texts[i] for i in sort_order]

    # ── Load mô hình ──────────────────────────────────────────────────────────
    local_model_dir = PROJECT_DIR / "models" / "intfloat_multilingual-e5-small"
    model_source = str(local_model_dir) if local_model_dir.exists() else MODEL_NAME
    print(f"\nLoad mô hình: {model_source} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | batch_size: {batch_size}")
    model = SentenceTransformer(model_source, device=device)
    DIM = model.get_sentence_embedding_dimension()
    print(f"Embedding dimension: {DIM}")

    # ── Kiểm tra checkpoint ───────────────────────────────────────────────────
    start_batch = 0
    sorted_embeddings = np.zeros((N, DIM), dtype=np.float32)

    if CKPT_EMB.exists() and CKPT_META.exists():
        with open(CKPT_META, "r", encoding="utf-8") as f:
            ckpt_info = json.load(f)
        if (
            ckpt_info.get("n_movies") == N
            and ckpt_info.get("batch_size") == batch_size
            and ckpt_info.get("scope") == args.scope
        ):
            done_rows = int(ckpt_info["done_rows"])
            start_batch = int(ckpt_info["next_batch"])
            sorted_embeddings[:done_rows] = np.load(CKPT_EMB)[:done_rows]
            print(f"\nTiếp tục từ checkpoint: đã xử lý {done_rows:,}/{N:,} phim (batch {start_batch})")
        else:
            print("\nCheckpoint không khớp cấu hình hiện tại, bắt đầu từ đầu ...")
    else:
        print("\nBắt đầu từ đầu ...")

    # ── Sinh embedding theo batch ─────────────────────────────────────────────
    n_batches = (N + batch_size - 1) // batch_size
    t0 = time.time()
    session_offset = start_batch * batch_size

    for b in range(start_batch, n_batches):
        lo = b * batch_size
        hi = min(lo + batch_size, N)
        batch_texts = [E5_PREFIX + t for t in sorted_texts[lo:hi]]

        vecs = model.encode(
            batch_texts,
            batch_size=batch_size,
            normalize_embeddings=NORMALIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        sorted_embeddings[lo:hi] = vecs.astype(np.float32)

        elapsed = time.time() - t0
        session_done = hi - session_offset
        speed = session_done / elapsed if elapsed > 0 else 0
        eta_s = (N - hi) / speed if speed > 0 else 0
        if (b + 1) % 25 == 0 or b == n_batches - 1 or b == start_batch:
            print(
                f"  Batch {b+1:4d}/{n_batches} | {hi:,}/{N:,} phim | "
                f"{speed:.1f} phim/s | ETA {eta_s/60:.1f} min",
                flush=True,
            )

        if (b + 1) % 50 == 0 or b == n_batches - 1:
            np.save(CKPT_EMB, sorted_embeddings[:hi])
            with open(CKPT_META, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "scope": args.scope,
                        "n_movies": N,
                        "batch_size": batch_size,
                        "done_rows": hi,
                        "next_batch": b + 1,
                    },
                    f,
                )

    # Khôi phục thứ tự gốc của movies_content
    embeddings = sorted_embeddings[inv_order]
    assert embeddings.shape == (N, DIM), f"Shape mismatch: {embeddings.shape}"

    np.save(EMBED_PATH, embeddings)
    print(f"Đã lưu: {EMBED_PATH} ({embeddings.nbytes / 1e6:.1f} MB)")

    id_index = {str(tmdb_id): idx for idx, tmdb_id in enumerate(ids)}
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(id_index, f)
    print(f"Đã lưu: {INDEX_PATH} ({len(id_index):,} entries)")

    meta = {
        "model": MODEL_NAME,
        "scope": args.scope,
        "dim": DIM,
        "n_movies": N,
        "batch_size": batch_size,
        "normalize": NORMALIZE,
        "prefix": E5_PREFIX,
        "device": device,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Đã lưu: {META_PATH}")

    for p in (CKPT_EMB, CKPT_META):
        if p.exists():
            p.unlink()

    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nL2 norm (mean/min/max): {norms.mean():.6f} / {norms.min():.6f} / {norms.max():.6f}")
    print(f"Hoàn tất trong {(time.time() - t0)/60:.1f} phút.")


if __name__ == "__main__":
    main()
