"""
Quản lý tài khoản người dùng và lịch sử đánh giá phim bằng SQLite (data/app.db)
để hỗ trợ cá nhân hóa thời gian thực cho người dùng mới tạo trên Web Demo.
"""

from contextlib import contextmanager
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Any, Dict, Iterator, List, Optional

from src.config import APP_DB_PATH, CUSTOM_USER_ID_OFFSET, MAX_RATING, MIN_RATING

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")


@contextmanager
def _connect(db_path: Path = APP_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path = APP_DB_PATH) -> None:
    """Khởi tạo các bảng accounts và account_ratings nếu chưa tồn tại."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS account_ratings (
                account_id INTEGER NOT NULL,
                tmdb_id INTEGER NOT NULL,
                movie_id INTEGER,
                title TEXT NOT NULL,
                genres_text TEXT NOT NULL DEFAULT '',
                rating REAL NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (account_id, tmdb_id),
                FOREIGN KEY (account_id) REFERENCES accounts(id) ON DELETE CASCADE
            );
            """
        )


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), expected_hex)


def to_virtual_user_id(account_id: int) -> int:
    return CUSTOM_USER_ID_OFFSET + int(account_id)


def from_virtual_user_id(user_id: int) -> Optional[int]:
    if int(user_id) > CUSTOM_USER_ID_OFFSET:
        return int(user_id) - CUSTOM_USER_ID_OFFSET
    return None


def create_account(
    username: str,
    password: str,
    display_name: str = "",
    db_path: Path = APP_DB_PATH,
) -> Dict[str, Any]:
    """Tạo tài khoản mới và trả về thông tin tài khoản."""
    uname = (username or "").strip().lower()
    if not _USERNAME_RE.match(uname):
        raise ValueError("Tên đăng nhập phải dài 3–32 ký tự (chỉ gồm chữ, số, _, ., -).")
    if not password or len(password) < 4:
        raise ValueError("Mật khẩu phải có ít nhất 4 ký tự.")

    dname = (display_name or "").strip() or uname
    pw_hash = _hash_password(password)
    now = int(time.time())

    init_db(db_path)
    with _connect(db_path) as conn:
        try:
            cur = conn.execute(
                "INSERT INTO accounts (username, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (uname, dname, pw_hash, now),
            )
            acc_id = int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Tên đăng nhập '{uname}' đã tồn tại.") from exc

    return {
        "account_id": acc_id,
        "virtual_user_id": to_virtual_user_id(acc_id),
        "username": uname,
        "display_name": dname,
        "rating_count": 0,
    }


def authenticate_account(
    username: str,
    password: str,
    db_path: Path = APP_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Xác thực đăng nhập và trả về thông tin tài khoản nếu hợp lệ."""
    uname = (username or "").strip().lower()
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT a.id, a.username, a.display_name, a.password_hash,
                   COUNT(r.tmdb_id) AS rating_count
            FROM accounts a
            LEFT JOIN account_ratings r ON r.account_id = a.id
            WHERE a.username = ?
            GROUP BY a.id
            """,
            (uname,),
        ).fetchone()

    if row is None or not _verify_password(password or "", row["password_hash"]):
        return None

    acc_id = int(row["id"])
    return {
        "account_id": acc_id,
        "virtual_user_id": to_virtual_user_id(acc_id),
        "username": row["username"],
        "display_name": row["display_name"],
        "rating_count": int(row["rating_count"]),
    }


def get_account_by_id(account_id: int, db_path: Path = APP_DB_PATH) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT a.id, a.username, a.display_name, COUNT(r.tmdb_id) AS rating_count
            FROM accounts a
            LEFT JOIN account_ratings r ON r.account_id = a.id
            WHERE a.id = ?
            GROUP BY a.id
            """,
            (int(account_id),),
        ).fetchone()
    if row is None:
        return None
    acc_id = int(row["id"])
    return {
        "account_id": acc_id,
        "virtual_user_id": to_virtual_user_id(acc_id),
        "username": row["username"],
        "display_name": row["display_name"],
        "rating_count": int(row["rating_count"]),
    }


def list_accounts(db_path: Path = APP_DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.username, a.display_name, COUNT(r.tmdb_id) AS rating_count
            FROM accounts a
            LEFT JOIN account_ratings r ON r.account_id = a.id
            GROUP BY a.id
            ORDER BY a.id DESC
            """
        ).fetchall()
    return [
        {
            "account_id": int(r["id"]),
            "virtual_user_id": to_virtual_user_id(int(r["id"])),
            "username": r["username"],
            "display_name": r["display_name"],
            "rating_count": int(r["rating_count"]),
        }
        for r in rows
    ]


def upsert_rating(
    account_id: int,
    tmdb_id: int,
    movie_id: Optional[int],
    title: str,
    genres_text: str,
    rating: float,
    db_path: Path = APP_DB_PATH,
) -> Dict[str, Any]:
    """Lưu hoặc cập nhật điểm đánh giá phim cho tài khoản."""
    score = round(min(max(float(rating), MIN_RATING), MAX_RATING) * 2.0) / 2.0
    now = int(time.time())
    init_db(db_path)
    with _connect(db_path) as conn:
        acc = conn.execute("SELECT id FROM accounts WHERE id = ?", (int(account_id),)).fetchone()
        if acc is None:
            raise ValueError(f"Không tìm thấy tài khoản id={account_id}.")
        conn.execute(
            """
            INSERT INTO account_ratings (account_id, tmdb_id, movie_id, title, genres_text, rating, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_id, tmdb_id) DO UPDATE SET
                movie_id = excluded.movie_id,
                title = excluded.title,
                genres_text = excluded.genres_text,
                rating = excluded.rating,
                updated_at = excluded.updated_at
            """,
            (
                int(account_id),
                int(tmdb_id),
                int(movie_id) if movie_id is not None else None,
                str(title or ""),
                str(genres_text or ""),
                score,
                now,
            ),
        )
    return {
        "account_id": int(account_id),
        "tmdb_id": int(tmdb_id),
        "movie_id": int(movie_id) if movie_id is not None else None,
        "rating": score,
    }


def get_account_ratings(account_id: int, db_path: Path = APP_DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT tmdb_id, movie_id, title, genres_text, rating, updated_at
            FROM account_ratings
            WHERE account_id = ?
            ORDER BY rating DESC, updated_at DESC
            """,
            (int(account_id),),
        ).fetchall()
    return [
        {
            "tmdbId": int(r["tmdb_id"]),
            "movieId": int(r["movie_id"]) if r["movie_id"] is not None else None,
            "title": r["title"],
            "genres_text": r["genres_text"],
            "rating": float(r["rating"]),
            "updated_at": int(r["updated_at"]),
        }
        for r in rows
    ]


def get_all_accounts_ratings(db_path: Path = APP_DB_PATH) -> Dict[int, List[Dict[str, Any]]]:
    """Đọc toàn bộ lịch sử đánh giá của các tài khoản tự tạo (dùng khi khởi động server)."""
    init_db(db_path)
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT account_id, tmdb_id, movie_id, title, genres_text, rating, updated_at
            FROM account_ratings
            ORDER BY updated_at DESC
            """
        ).fetchall()
    for r in rows:
        acc_id = int(r["account_id"])
        grouped.setdefault(acc_id, []).append(
            {
                "tmdbId": int(r["tmdb_id"]),
                "movieId": int(r["movie_id"]) if r["movie_id"] is not None else None,
                "title": r["title"],
                "genres_text": r["genres_text"],
                "rating": float(r["rating"]),
                "updated_at": int(r["updated_at"]),
            }
        )
    return grouped
