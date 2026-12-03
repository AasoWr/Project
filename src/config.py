"""
Cấu hình đường dẫn và hằng số dùng chung cho toàn bộ hệ thống gợi ý phim.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_ARCHIVE_DIR = DATA_DIR / "raw" / "archive"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DATA_DIR = DATA_DIR / "evaluation"

MODELS_DIR = PROJECT_DIR / "models"
LOCAL_E5_DIR = MODELS_DIR / "intfloat_multilingual-e5-small"
EMBEDDINGS_DIR = MODELS_DIR / "embeddings"
CF_MODELS_DIR = MODELS_DIR / "cf"

REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

E5_MODEL_NAME = "intfloat/multilingual-e5-small"
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "

MOVIES_CONTENT_PATH = PROCESSED_DIR / "movies_content.csv"
RATINGS_DATASET_PATH = PROCESSED_DIR / "ratings_dataset.csv"
TRAIN_RATINGS_PATH = PROCESSED_DIR / "train_ratings.csv"
TEST_RATINGS_PATH = PROCESSED_DIR / "test_ratings.csv"
LINKS_CATALOG_PATH = PROCESSED_DIR / "links_catalog.csv"
APP_DB_PATH = DATA_DIR / "app.db"
CUSTOM_USER_ID_OFFSET = 100000

EMBEDDINGS_PATH = EMBEDDINGS_DIR / "movie_embeddings.npy"
MOVIE_ID_INDEX_PATH = EMBEDDINGS_DIR / "movie_id_index.json"
EMBEDDING_META_PATH = EMBEDDINGS_DIR / "embedding_meta.json"

MIN_RATING = 0.5
MAX_RATING = 5.0
RELEVANCE_THRESHOLD = 4.0
