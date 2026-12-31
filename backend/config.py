"""
Configuration, logging, and core tokenization helpers for the Opti Matrix RAG backend.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
from typing import Iterable


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("rag_backend")


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


BASE_DIR = Path(__file__).resolve().parent.parent
COMPANY_DATA_DIR = (
    BASE_DIR / "ChatUI" / "company_data"
    if (BASE_DIR / "ChatUI" / "company_data").exists()
    and any((BASE_DIR / "ChatUI" / "company_data").iterdir())
    else BASE_DIR / "company_data"
)
DENSE_CACHE_PATH = BASE_DIR / "backend" / ".dense_cache.npz"
MEMORY_DB_PATH = Path(os.environ.get("MEMORY_DB_PATH", str(BASE_DIR / "data" / "memory.db")))
MEMORY_RETENTION_DAYS = max(1, int(os.environ.get("MEMORY_RETENTION_DAYS", "30")))

LLAMA_CHAT_URL = os.environ.get("LLAMA_CHAT_URL", "http://127.0.0.1:1510/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "Qwen_Qwen3-1.7B-Q4_K_M.gguf")
ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()
] or ["*"]

ENABLE_FAQ_FAST_PATH = env_bool("ENABLE_FAQ_FAST_PATH", False)
ENABLE_PROJECT_FAST_PATH = env_bool("ENABLE_PROJECT_FAST_PATH", False)
ENABLE_MEMORY_FAST_PATH = env_bool("ENABLE_MEMORY_FAST_PATH", False)
ENABLE_RESPONSE_CACHE = env_bool("ENABLE_RESPONSE_CACHE", False)
ENABLE_DENSE_EMBEDDINGS = env_bool("ENABLE_DENSE_EMBEDDINGS", True)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

HOST = os.environ.get("RAG_HOST", "127.0.0.1")
PORT = int(os.environ.get("RAG_PORT", "2004"))

CHUNK_MAX_CHARS = int(os.environ.get("CHUNK_MAX_CHARS", "650"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHUNK_OVERLAP_CHARS", "80"))
TOP_K = int(os.environ.get("TOP_K", "3"))
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", "1200"))
MAX_CHUNKS_PER_SOURCE = int(os.environ.get("MAX_CHUNKS_PER_SOURCE", "2"))
MAX_HISTORY_MESSAGES = 4
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.5"))
MAX_BODY_BYTES = 1024 * 1024
MAX_TOKENS_CAP = int(os.environ.get("MAX_TOKENS_CAP", "512"))
MAX_SESSIONS = 50
MAX_MESSAGES_PER_SESSION = 100
MAX_CACHE_ENTRIES = 200
TIMEZONE_OFFSET_MINUTES = int(os.environ.get("TIMEZONE_OFFSET_MINUTES", "330"))
LLAMA_HEALTH_TIMEOUT = float(os.environ.get("LLAMA_HEALTH_TIMEOUT", "0.5"))
LLM_MAX_CONCURRENCY = max(1, int(os.environ.get("LLM_MAX_CONCURRENCY", "1")))
LLM_QUEUE_TIMEOUT = float(os.environ.get("LLM_QUEUE_TIMEOUT", "120.0"))
RATE_LIMIT_PER_MIN = max(0, int(os.environ.get("RATE_LIMIT_PER_MIN", "30")))

CONFIG_DATA_FILES = {"aliases.json", "facts.json"}
INDEXABLE_SUFFIXES = {".txt", ".json", ".md", ".csv"}
BRAND_FILENAME_TOKENS = {"opti", "matrix", "optimatrix", "txt", "json", "md", "csv"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "which", "who", "why",
    "how", "this", "these", "those", "you", "your", "i", "me", "my", "we",
    "our", "they", "their", "or", "if", "can", "do", "does", "did", "hai",
    "ka", "ki", "ke", "ko", "me", "se", "aur", "kya", "ye", "wo", "hain",
    "de", "do", "dena", "bata", "batao", "apna", "apni", "apne", "mujhe", "mereko",
}


def has_any_word(text: str, words: Iterable[str]) -> bool:
    """Return True if any word/phrase in `words` appears on word boundaries in `text`."""
    if not text:
        return False
    for word in words:
        w = word.strip()
        if w and re.search(rf"\b{re.escape(w)}\b", text, flags=re.IGNORECASE):
            return True
    return False


def stem_word(w: str) -> str:
    """Apply lightweight plural/inflection normalization for BM25 indexing."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if len(w) > 4 and w.endswith("es"):
        return w[:-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Tokenize and stem alphanumeric terms while filtering stopwords."""
    return [
        stem_word(t)
        for t in TOKEN_RE.findall(text.lower())
        if t not in STOPWORDS and len(t) > 1
    ]
