import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DOCS_DIR = ROOT_DIR / "login_demo_docs"
DATA_DIR = ROOT_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
STORAGE_DIR = DATA_DIR / "storage"
NODES_FILE = STORAGE_DIR / "nodes.json"
BM25_FILE = STORAGE_DIR / "bm25_index.json"
VECTOR_DB_PATH = DATA_DIR / "milvus_lite.db"
COLLECTION_NAME = "login_docs"

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
EMBED_DIM = int(os.getenv("EMBED_DIM", "512"))
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")

QUERY = "登录会话的有效期是多少分钟？"
TOP_K = int(os.getenv("TOP_K", "5"))
HIGHLIGHT_TOP_N = int(os.getenv("HIGHLIGHT_TOP_N", "3"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "10"))
RRF_K = int(os.getenv("RRF_K", "60"))

CHUNK_SIZE = 300
CHUNK_OVERLAP = 40

SESSION_DOC_NAME = "03-登录会话管理.md"
OLD_SESSION_PHRASE = "登录会话的有效期是30分钟"
NEW_SESSION_PHRASE = "登录会话的有效期是20分钟"
