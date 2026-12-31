"""
FastAPI RAG backend for Opti Matrix Solutions + local llama.cpp (Qwen3-1.7B).

Automatically indexes company knowledge from ChatUI/company_data (or ../company_data)
using hybrid retrieval (BM25 + character-trigram TF-IDF + optional background-loaded
dense embeddings), manages per-client session memory, enforces company-scope and
identity guardrails, and proxies OpenAI-compatible streaming/non-streaming
/v1/chat/completions requests to llama-server.
"""

from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import difflib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, AsyncIterator, Iterable
import urllib.parse
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


# ---------------------------------------------------------------------------
# Configuration & Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("rag_backend")


def _env_bool(name: str, default: bool = False) -> bool:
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

LLAMA_CHAT_URL = os.environ.get("LLAMA_CHAT_URL", "http://127.0.0.1:1510/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "Qwen_Qwen3-1.7B-Q4_K_M.gguf")
ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()
] or ["*"]

ENABLE_FAQ_FAST_PATH = _env_bool("ENABLE_FAQ_FAST_PATH", False)
ENABLE_PROJECT_FAST_PATH = _env_bool("ENABLE_PROJECT_FAST_PATH", False)
ENABLE_MEMORY_FAST_PATH = _env_bool("ENABLE_MEMORY_FAST_PATH", False)
ENABLE_RESPONSE_CACHE = _env_bool("ENABLE_RESPONSE_CACHE", False)
ENABLE_DENSE_EMBEDDINGS = _env_bool("ENABLE_DENSE_EMBEDDINGS", True)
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

CONFIG_DATA_FILES = {"aliases.json", "facts.json"}
INDEXABLE_SUFFIXES = {".txt", ".json", ".md", ".csv"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
BROKEN_URL_RE = re.compile(r"\b(https?)\s*:\s*//", re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "which", "who", "why",
    "how", "this", "these", "those", "you", "your", "i", "me", "my", "we",
    "our", "they", "their", "or", "if", "can", "do", "does", "did", "hai",
    "ka", "ki", "ke", "ko", "me", "se", "aur", "kya", "ye", "wo", "hain",
    "de", "do", "dena", "bata", "batao", "apna", "apni", "apne", "mujhe", "mereko",
}


# ---------------------------------------------------------------------------
# Text Processing, Hinglish Normalization & Chunking
# ---------------------------------------------------------------------------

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


def clean_broken_urls(text: str) -> str:
    """Normalize spaced URL colons like `https   : //example.com` into valid URLs."""
    return BROKEN_URL_RE.sub(lambda m: f"{m.group(1).lower()}://", text)


def _split_oversized_paragraph(para: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized paragraph on line boundaries first so URLs stay intact."""
    lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
    if len(lines) > 1:
        header = lines[0] if lines[0].endswith(":") and len(lines[0]) <= 120 else ""
        pieces: list[str] = []
        buf = ""
        for line in lines:
            if len(line) > max_chars:
                if buf:
                    pieces.append(buf)
                    buf = ""
                start = 0
                while start < len(line):
                    end = min(start + max_chars, len(line))
                    part = line[start:end].strip()
                    if part:
                        pieces.append(part)
                    if end >= len(line):
                        break
                    start = max(0, end - overlap)
            elif not buf:
                buf = line
            elif len(buf) + 1 + len(line) <= max_chars:
                buf = f"{buf}\n{line}"
            else:
                pieces.append(buf)
                buf = f"{header}\n{line}" if header and line != header else line
        if buf:
            pieces.append(buf)
        return pieces

    pieces = []
    start = 0
    while start < len(para):
        end = min(start + max_chars, len(para))
        if end < len(para):
            ws = para.rfind(" ", start, end)
            if ws > start + max_chars // 2:
                end = ws
        part = para[start:end].strip()
        if part:
            pieces.append(part)
        if end >= len(para):
            break
        start = max(0, end - overlap)
    return pieces


def chunk_text(text: str, source: str) -> list[dict[str, str]]:
    """Split document text into bounded, context-preserving chunks."""
    text = clean_broken_urls(text.replace("\r\n", "\n")).strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > CHUNK_MAX_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_paragraph(para, CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS))
        elif not current:
            current = para
        elif len(current) + 2 + len(para) <= CHUNK_MAX_CHARS:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            tail = ""
            if len(current) > CHUNK_OVERLAP_CHARS:
                raw_tail = current[-CHUNK_OVERLAP_CHARS:]
                cut_candidates = [i for i in (raw_tail.find(" "), raw_tail.find("\n")) if i != -1]
                tail = raw_tail[min(cut_candidates) + 1 :] if cut_candidates else ""
            candidate = f"{tail}\n\n{para}".strip() if tail else para
            current = candidate if len(candidate) <= CHUNK_MAX_CHARS else para

    if current:
        chunks.append(current)

    return [{"source": source, "text": c} for c in chunks]


def flatten_json(obj: Any, prefix: str = "") -> list[str]:
    """Recursively flatten arbitrary JSON objects into `key.path: value` lines."""
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                lines.extend(flatten_json(v, key_path))
            else:
                lines.append(f"{key_path}: {v}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj, 1):
            item_path = f"{prefix}[{i}]"
            if isinstance(item, (dict, list)):
                lines.extend(flatten_json(item, item_path))
            else:
                lines.append(f"{item_path}: {item}")
    else:
        lines.append(f"{prefix}: {obj}" if prefix else str(obj))
    return lines


def format_json_records(data: Any, prefix: str = "") -> list[str]:
    """Convert JSON structures into self-contained record strings (one record per chunk)."""
    if isinstance(data, list):
        blocks: list[str] = []
        for idx, item in enumerate(data, 1):
            if isinstance(item, dict):
                if "project_name" in item:
                    parts = [f"Client Portfolio Project (built by Opti Matrix): {item.get('project_name')}"]
                    if item.get("project_category"):
                        parts.append(f"Category: {item.get('project_category')}")
                    if item.get("programming_language"):
                        parts.append(f"Tech: {item.get('programming_language')}")
                    if item.get("project_site"):
                        parts.append(f"Link: {item.get('project_site')}")
                    blocks.append(" | ".join(parts))
                else:
                    blocks.append("\n".join(flatten_json(item, prefix=prefix)))
            elif isinstance(item, list):
                blocks.append("\n".join(flatten_json(item, prefix=f"Item {idx}")))
            else:
                blocks.append(f"{prefix} {idx}: {item}".strip())
        return blocks
    if isinstance(data, dict):
        blocks = []
        for key, val in data.items():
            if isinstance(val, list):
                blocks.extend(format_json_records(val, prefix=str(key)))
            elif isinstance(val, dict):
                blocks.append("\n".join(flatten_json(val, prefix=str(key))))
            else:
                blocks.append(f"{key}: {val}")
        return blocks
    return [str(data)]


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    """Extract normalized character n-grams for typo-tolerant semantic cosine similarity."""
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()
    if len(cleaned) < n:
        return Counter({cleaned: 1}) if cleaned else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


HINGLISH_REPLACEMENTS = [
    (r"\b(?:kisne|kis\s+ne)\s+(?:banaya|bnya|bnaya|banai|bnai|made|created|developed|built)\s+(?:tumhe|tujhe|aapko|apko|you|hai|h)\b", "who developed you"),
    (r"\b(tu|tum|aap|ap)\s+(kon|kaun)\s+(hai|ho|h)\b", "who are you"),
    (r"\b(kon|kaun)\s+(hai|ho|h)\s+(tu|tum|aap|ap)\b", "who are you"),
    (r"\bwho\s+r\s+u\b", "who are you"),
    (r"\b(tere|tumhare|aapke)\s+(bare|baare)\s+me\b", "about you opti matrix"),
    (r"\b(puchu|poochu|puchhu|pooch)\b", "ask"),
    (r"\b(kon|kaun)\s+(hai|ho|h)\b", "who is"),
    (r"\b(kahan|kaha|kidhar)\b", "where location address office"),
    (r"\b(banvani|banwani|banani|bnani|bnvani|bnwana|banana|banwana|bana|banwa)\b", "develop build"),
    (r"\b(skte|sakte|sakta|sakti)\b", "can"),
    (r"\b(bata|batao|bataiye|btao|btaiye|dikhao|dikha|dikhaiye)\b", "show share"),
    (r"\b(apna|apni|apne|tumhara|tumhari|tumhare|aapka|aapki|aapke)\b", "your company"),
    (r"\b(kab)\b", "when started founded"),
    (r"\b(unhone|inhone)\b", "they"),
    (r"\b(koi)\b", "any"),
    (r"\b(kitne|kitna|kitni)\b", "how many"),
    (r"\b(sare|saare|sabhi|sab)\b", "all"),
    (r"\b(paisa|kharcha)\b", "payment pricing cost"),
    (r"\b(kese|kaise|kesi|kaisi)\b", "how"),
    (r"\b(konsi|kaunsi|konsa|kaunsa)\b", "which what"),
    (r"\b(dete\s+ho|deta\s+hai|krte\s+ho|karte\s+ho|karwate\s+ho|banate\s+ho)\b", "do you provide offer"),
    (r"\b(kru|karu|karun|karen|kare|karo|krte|karte|karta)\b", "do"),
    (r"\b(ke\s+sath|ke\s+saath)\b", "with"),
    (r"\b(connect|baat|milna|sampark)\b", "contact connect"),
    (r"\b(bande|staff)\b", "employees team"),
    (r"\blog(?=\s+(?:hai|hain|ke|ka|ki|ko|se|me|mein|kaam|kaun|kitne|kitna|kab|kahan)\b)", "employees team"),
    (r"\b(anaa|aana|ana|aanaa)\b", "join career visit office"),
    (r"\b(mujhe|muze|mjhe|mughe)\b", "i want"),
    (r"\b(bss|bas)\b", "only"),
    (r"\b(kaam)\b", "work services"),
    (r"\b(chahiye|chahte)\b", "want need"),
    (r"\b(kya)\b", "what"),
]

TYPO_CORRECTION_VOCAB = (
    "contact", "details", "payment", "terms", "projects", "project", "portfolio",
    "linkedin", "instagram", "facebook", "youtube", "twitter", "pinterest",
    "website", "websites", "mobile", "office", "offices", "location", "address",
    "salary", "holiday", "holidays", "founder", "owner", "developed", "created",
    "services", "company", "ahmedabad", "bhuj", "vishal", "shah", "wordpress",
)

NON_TYPO_WORDS = {
    "contract", "contracts", "content", "contest", "context", "direct",
    "format", "import", "report", "support", "create", "credit", "design",
    "market", "custom", "client", "clients", "server", "public", "record",
    "develop", "developing", "developer", "step", "steps", "process", "project", "projects",
}


def normalize_hinglish(text: str) -> str:
    """Normalize Hinglish query tokens and domain typos while leaving standard English unchanged."""
    out = text.strip()
    for pattern, repl in HINGLISH_REPLACEMENTS:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)

    def _fix_typo(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if len(low) < 4 or low in STOPWORDS or low in TYPO_CORRECTION_VOCAB or low in NON_TYPO_WORDS:
            return word
        close = difflib.get_close_matches(low, TYPO_CORRECTION_VOCAB, n=1, cutoff=0.78)
        return close[0] if close else word

    return re.sub(r"\b[a-zA-Z]+\b", _fix_typo, out)


def strip_think_tags(text: str) -> str:
    """Remove Qwen `<think>...</think>` reasoning blocks from non-streaming output."""
    return THINK_BLOCK_RE.sub("", text).strip()


class ThinkTagStreamFilter:
    """Incremental filter that strips `<think>...</think>` blocks from SSE deltas."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""
        self._emitted_any = False

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self._buf += text
        out_parts: list[str] = []

        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                end_idx = low.find(self._CLOSE)
                if end_idx != -1:
                    self._in_think = False
                    self._buf = self._buf[end_idx + len(self._CLOSE) :]
                    if not self._emitted_any:
                        self._buf = self._buf.lstrip("\r\n")
                    continue
                keep = len(self._CLOSE) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break

            start_idx = low.find(self._OPEN)
            if start_idx != -1:
                head = self._buf[:start_idx]
                if head:
                    out_parts.append(head)
                    self._emitted_any = True
                self._in_think = True
                self._buf = self._buf[start_idx + len(self._OPEN) :]
                continue

            # Hold back any trailing partial `<think>` prefix split across chunks.
            hold = 0
            max_prefix = min(len(self._OPEN) - 1, len(low))
            for length in range(max_prefix, 0, -1):
                if self._OPEN.startswith(low[-length:]):
                    hold = length
                    break
            if hold:
                emit = self._buf[:-hold]
                self._buf = self._buf[-hold:]
            else:
                emit = self._buf
                self._buf = ""
            if emit:
                out_parts.append(emit)
                self._emitted_any = True
            break

        return "".join(out_parts)

    def flush(self) -> str:
        if self._in_think or not self._buf:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        self._emitted_any = True
        return rem


# ---------------------------------------------------------------------------
# Embedding Singleton & Hybrid Company Knowledge Index
# ---------------------------------------------------------------------------

_DENSE_MODEL_LOCK = threading.Lock()
_DENSE_MODELS: dict[str, Any] = {}
_DENSE_MODEL_FAILED: set[str] = set()


def get_dense_model(model_id: str) -> Any | None:
    """Return a cached SentenceTransformer model, preferring offline cache first."""
    with _DENSE_MODEL_LOCK:
        if model_id in _DENSE_MODELS:
            return _DENSE_MODELS[model_id]
        if model_id in _DENSE_MODEL_FAILED:
            return None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            try:
                model = SentenceTransformer(model_id, local_files_only=True)
            except Exception:
                model = SentenceTransformer(model_id)
            _DENSE_MODELS[model_id] = model
            return model
        except Exception:
            _DENSE_MODEL_FAILED.add(model_id)
            logger.info("Dense embedding model %s unavailable; using BM25 + char-trigram hybrid", model_id)
            return None


class CompanyIndex:
    """Thread-safe, auto-refreshing hybrid index over company_data files."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._signature: tuple[tuple[str, float, int], ...] = ()
        self._dense_signature: tuple[tuple[str, float, int], ...] = ()
        self._dense_loading_sig: tuple[tuple[str, float, int], ...] | None = None
        self.dense_status: str = "disabled"
        self.chunks: list[dict[str, str]] = []
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 1.0
        self.file_count: int = 0
        self.aliases: dict[str, list[str]] = {}
        self.ngram_vecs: list[dict[str, float]] = []
        self.ngram_norms: list[float] = []
        self.ngram_idf: dict[str, float] = {}
        self.dense_model: Any = None
        self.dense_vecs: Any = []
        self._vocab_list: list[str] = []
        self._fuzzy_cache: dict[str, list[str]] = {}

    @property
    def version(self) -> tuple[tuple[str, float, int], ...]:
        """Public index signature used for cache key invalidation."""
        return self._signature

    def _scan_signature(self) -> tuple[tuple[str, float, int], ...]:
        if not self.data_dir.exists():
            return ()
        items: list[tuple[str, float, int]] = []
        for path in sorted(self.data_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in INDEXABLE_SUFFIXES:
                stat = path.stat()
                items.append((str(path), stat.st_mtime, stat.st_size))
        return tuple(items)

    def _load_aliases(self) -> dict[str, list[str]]:
        aliases_path = self.data_dir / "aliases.json"
        if not aliases_path.exists():
            return {}
        try:
            raw = json.loads(aliases_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, dict):
                return {
                    str(k).lower(): [str(v).lower() for v in vals]
                    for k, vals in raw.items()
                    if isinstance(vals, list)
                }
        except Exception:
            logger.exception("Failed to load aliases.json")
        return {}

    def ensure_fresh(self, background_dense: bool = True) -> None:
        """Rebuild sparse/trigram index synchronously if files changed; warm dense embeddings safely."""
        sig = self._scan_signature()
        should_warm_dense = False
        dense_texts: list[str] = []

        with self._lock:
            if sig != self._signature:
                self._rebuild(sig)

            dense_enabled = _env_bool("ENABLE_DENSE_EMBEDDINGS", ENABLE_DENSE_EMBEDDINGS)
            if not dense_enabled:
                self.dense_status = "disabled"
            elif self.chunks and self._dense_signature != sig and self._dense_loading_sig != sig:
                self.dense_status = "loading"
                self._dense_loading_sig = sig
                dense_texts = [f"{c['source']}: {c['text']}" for c in self.chunks]
                should_warm_dense = True

        if should_warm_dense:
            if background_dense:
                t = threading.Thread(
                    target=self._populate_dense_vectors,
                    args=(sig, dense_texts),
                    daemon=True,
                )
                t.start()
            else:
                self._populate_dense_vectors(sig, dense_texts)

    def _populate_dense_vectors(
        self,
        expected_sig: tuple[tuple[str, float, int], ...],
        texts: list[str],
    ) -> None:
        model_id = os.environ.get("EMBEDDING_MODEL", EMBEDDING_MODEL)
        model = get_dense_model(model_id)
        if model is None:
            with self._lock:
                if self._dense_loading_sig == expected_sig:
                    self._dense_loading_sig = None
                    self.dense_status = "unavailable"
            return

        try:
            embs = model.encode(texts, normalize_embeddings=True)
            vecs = np.asarray(embs, dtype="float32") if np is not None else [e.tolist() for e in embs]
        except Exception:
            logger.exception("Failed computing dense embeddings")
            with self._lock:
                if self._dense_loading_sig == expected_sig:
                    self._dense_loading_sig = None
                    self.dense_status = "unavailable"
            return

        with self._lock:
            if self._signature == expected_sig:
                self.dense_model = model
                self.dense_vecs = vecs
                self._dense_signature = expected_sig
                self.dense_status = "ready"
                logger.info("Dense embeddings ready (model=%s, chunks=%d)", model_id, len(texts))
            if self._dense_loading_sig == expected_sig:
                self._dense_loading_sig = None

    def _rebuild(self, sig: tuple[tuple[str, float, int], ...]) -> None:
        new_chunks: list[dict[str, str]] = []
        file_count = 0
        self.aliases = self._load_aliases()

        for path_str, _, _ in sig:
            path = Path(path_str)
            if path.name.lower() in CONFIG_DATA_FILES:
                continue
            rel = str(path.relative_to(self.data_dir))
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                logger.warning("Could not read data file: %s", rel)
                continue

            file_count += 1
            if path.suffix.lower() == ".json":
                try:
                    parsed = json.loads(raw)
                    for block in format_json_records(parsed):
                        new_chunks.extend(chunk_text(block, rel))
                except json.JSONDecodeError:
                    new_chunks.extend(chunk_text(raw, rel))
            else:
                new_chunks.extend(chunk_text(raw, rel))

        tfs: list[Counter[str]] = []
        dfs: Counter[str] = Counter()
        lens: list[int] = []
        raw_ngrams: list[Counter[str]] = []
        ng_df: Counter[str] = Counter()

        for ch in new_chunks:
            combined = f"{ch['source']} {ch['text']}"
            toks = tokenize(combined)
            tf = Counter(toks)
            tfs.append(tf)
            lens.append(len(toks))
            for term in tf:
                dfs[term] += 1

            ng = char_ngrams(combined)
            raw_ngrams.append(ng)
            for gram in ng:
                ng_df[gram] += 1

        n_docs = len(new_chunks) or 1
        ng_idf = {g: math.log(1.0 + n_docs / (1.0 + df)) for g, df in ng_df.items()}
        ng_vecs: list[dict[str, float]] = []
        ng_norms: list[float] = []
        for ng in raw_ngrams:
            vec = {g: (1.0 + math.log(c)) * ng_idf[g] for g, c in ng.items() if g in ng_idf}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            ng_vecs.append(vec)
            ng_norms.append(norm)

        self.chunks = new_chunks
        self.term_freqs = tfs
        self.doc_freqs = dfs
        self.doc_lens = lens
        self.avg_dl = (sum(lens) / len(lens)) if lens else 1.0
        self.file_count = file_count
        self._vocab_list = list(dfs.keys())
        self._fuzzy_cache = {}
        self.ngram_idf = ng_idf
        self.ngram_vecs = ng_vecs
        self.ngram_norms = ng_norms
        self.dense_vecs = []
        self._dense_signature = ()
        self._signature = sig

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, str]]:
        """Run hybrid BM25 + semantic similarity search over indexed company chunks."""
        self.ensure_fresh(background_dense=True)
        effective_top_k = top_k if top_k is not None else TOP_K

        with self._lock:
            if not self.chunks:
                return []

            q_tokens_raw = tokenize(query)
            build_intent = has_any_word(
                query, ("build", "develop", "create", "make", "want", "need", "how to", "how do we", "process", "quote", "quotation")
            )
            expanded: list[str] = []
            for tok in q_tokens_raw:
                expanded.append(tok)
                if tok not in self.doc_freqs and len(tok) >= 4:
                    cached = self._fuzzy_cache.get(tok)
                    if cached is None:
                        cached = difflib.get_close_matches(tok, self._vocab_list, n=2, cutoff=0.75)
                        self._fuzzy_cache[tok] = cached
                    expanded.extend(cached)
                if tok == "start" and build_intent:
                    expanded.extend(["process", "quotation", "requirement", "service"])
                elif tok in self.aliases:
                    expanded.extend(self.aliases[tok])
            q_tokens = list(dict.fromkeys(expanded))

            q_lower = query.lower().strip()
            n_docs = len(self.chunks)
            k1 = 1.5
            b = 0.75
            brand_filename_tokens = {"opti", "matrix", "optimatrix", "txt", "json", "md", "csv"}

            q_ng = char_ngrams(query)
            q_ng_vec = {
                g: (1.0 + math.log(c)) * self.ngram_idf[g]
                for g, c in q_ng.items()
                if g in self.ngram_idf
            }
            q_ng_norm = math.sqrt(sum(v * v for v in q_ng_vec.values())) or 1.0

            dense_sims: list[float] | None = None
            has_aligned_dense = (
                self.dense_model is not None
                and self._dense_signature == self._signature
                and len(self.dense_vecs) == n_docs
            )
            if has_aligned_dense:
                try:
                    q_emb = self.dense_model.encode([query], normalize_embeddings=True)[0]
                    if np is not None and isinstance(self.dense_vecs, np.ndarray):
                        dense_sims = (self.dense_vecs @ np.asarray(q_emb, dtype="float32")).tolist()
                    else:
                        q_list = q_emb.tolist()
                        dense_sims = [sum(a * b_v for a, b_v in zip(q_list, dv)) for dv in self.dense_vecs]
                except Exception:
                    dense_sims = None

            bm25_scores: list[float] = []
            sem_scores: list[float] = []
            for idx, tf in enumerate(self.term_freqs):
                dl = self.doc_lens[idx] or 1
                bm25 = 0.0
                source_tokens = set(tokenize(self.chunks[idx]["source"])) - brand_filename_tokens
                for term in q_tokens:
                    if term in source_tokens:
                        bm25 += 0.8
                    f = tf.get(term, 0)
                    if f == 0:
                        continue
                    df = self.doc_freqs.get(term, 0)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    denom = f + k1 * (1.0 - b + b * (dl / self.avg_dl))
                    bm25 += idf * (f * (k1 + 1.0)) / denom

                if q_lower and q_lower in self.chunks[idx]["text"].lower():
                    bm25 += 3.0

                if dense_sims is not None:
                    cos_sim = dense_sims[idx]
                elif q_ng_vec and idx < len(self.ngram_vecs):
                    d_vec = self.ngram_vecs[idx]
                    dot = sum(val * d_vec.get(g, 0.0) for g, val in q_ng_vec.items())
                    cos_sim = dot / (q_ng_norm * self.ngram_norms[idx])
                else:
                    cos_sim = 0.0

                bm25_scores.append(bm25)
                sem_scores.append(max(0.0, float(cos_sim)))

            max_bm25 = max(bm25_scores) if bm25_scores else 0.0
            scored: list[tuple[float, int]] = []
            for idx, (bm25, cos_sim) in enumerate(zip(bm25_scores, sem_scores)):
                bm25_norm = (bm25 / max_bm25) if max_bm25 > 0 else 0.0
                if bm25 == 0.0 and cos_sim < 0.22:
                    continue
                hybrid = (0.65 * bm25_norm + 0.35 * cos_sim) * max(max_bm25, 3.0)
                if hybrid >= MIN_SCORE:
                    scored.append((hybrid, idx))

            scored.sort(key=lambda x: x[0], reverse=True)
            if not scored:
                return []

            out: list[dict[str, str]] = []
            total_chars = 0
            per_source: Counter[str] = Counter()
            for _, idx in scored:
                ch = self.chunks[idx]
                if per_source[ch["source"]] >= MAX_CHUNKS_PER_SOURCE:
                    continue
                if total_chars + len(ch["text"]) > MAX_CONTEXT_CHARS and out:
                    continue
                out.append(ch)
                per_source[ch["source"]] += 1
                total_chars += len(ch["text"])
                if len(out) >= effective_top_k:
                    break
            return out


class FactsStore:
    """Signature-cached loader for company_data/facts.json."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._sig: tuple[float, int] | None = None
        self._facts: dict[str, Any] = {}

    def get(self) -> dict[str, Any]:
        facts_path = self.data_dir / "facts.json"
        if not facts_path.exists():
            with self._lock:
                self._sig = None
                self._facts = {}
            return {}
        stat = facts_path.stat()
        sig = (stat.st_mtime, stat.st_size)
        with self._lock:
            if sig != self._sig:
                try:
                    loaded = json.loads(facts_path.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(loaded, dict):
                        self._facts = loaded
                except Exception:
                    logger.exception("Failed to load facts.json")
                self._sig = sig
            return self._facts


INDEX = CompanyIndex(COMPANY_DATA_DIR)
FACTS = FactsStore(COMPANY_DATA_DIR)
SESSION_LOCK = threading.Lock()
SESSION_MEMORY: dict[str, dict[str, dict[str, Any]]] = {}
CACHE_LOCK = threading.Lock()
RESPONSE_CACHE: OrderedDict[str, str] = OrderedDict()


# ---------------------------------------------------------------------------
# Session Memory & User Name Extraction
# ---------------------------------------------------------------------------

def _sanitize_messages_list(raw_msgs: Any) -> list[dict[str, str]]:
    if not isinstance(raw_msgs, list):
        return []
    cleaned = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in raw_msgs
        if isinstance(m, dict) and m.get("role") in {"user", "assistant"}
    ]
    return cleaned[-MAX_MESSAGES_PER_SESSION:]


def update_session_memory(
    client_id: str | None,
    chat_id: str | None,
    messages: list[dict[str, Any]],
    sessions: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Sync and isolate per-client session history with LRU eviction at MAX_SESSIONS."""
    if not client_id:
        return []

    namespace = str(client_id)
    with SESSION_LOCK:
        ns_store = SESSION_MEMORY.setdefault(namespace, {})
        if isinstance(sessions, list):
            for idx, s in enumerate(sessions):
                if not isinstance(s, dict):
                    continue
                sid = str(s.get("id") or f"session-{idx + 1}")
                ns_store[sid] = {
                    "id": sid,
                    "title": str(s.get("title") or "Untitled"),
                    "updated": int(s.get("updated") or 0),
                    "messages": _sanitize_messages_list(s.get("messages")),
                }
        if chat_id and messages:
            cid = str(chat_id)
            existing = ns_store.get(cid, {})
            first_user = next(
                (str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"),
                "New chat",
            )
            ns_store[cid] = {
                "id": cid,
                "title": existing.get("title") or first_user[:40],
                "updated": existing.get("updated") or int(time.time() * 1000),
                "messages": _sanitize_messages_list(messages),
            }
        if len(ns_store) > MAX_SESSIONS:
            by_lru = sorted(ns_store.items(), key=lambda kv: kv[1].get("updated", 0))
            for old_sid, _ in by_lru[: len(ns_store) - MAX_SESSIONS]:
                ns_store.pop(old_sid, None)
        return sorted(ns_store.values(), key=lambda x: x.get("updated", 0))


def _extract_user_name(
    messages: list[dict[str, Any]],
    ordered_sessions: list[dict[str, Any]] | None = None,
) -> str:
    """Extract user's introduced name from the current conversation only (no cross-chat leakage)."""
    del ordered_sessions
    non_names = {
        "looking", "interested", "here", "asking", "from", "not", "sure", "new",
        "good", "fine", "ok", "okay", "who", "a", "an", "the", "owner", "ceo",
        "founder", "boss", "opti", "matrix", "optimatrix", "vishal", "bot", "ai", "assistant",
    }
    pattern = re.compile(
        r"\b(?:i\s*'?m|i\s+am|my\s+name\s+is|mera\s+naam)\s+([a-zA-Z]{2,20}(?:\s+[a-zA-Z]{2,20})?)",
        flags=re.IGNORECASE,
    )
    found = ""
    for m in messages:
        if m.get("role") != "user":
            continue
        nm = pattern.search(str(m.get("content", "")))
        if nm:
            words = [w for w in nm.group(1).strip().split() if w.lower() not in non_names]
            if words:
                found = " ".join(w.capitalize() for w in words[:2])
    return found


def _last_user_raw_and_norm(messages: list[dict[str, Any]]) -> tuple[str, str]:
    for m in reversed(messages):
        if m.get("role") == "user":
            raw = str(m.get("content", "")).strip()
            return raw, normalize_hinglish(raw).lower().strip()
    return "", ""


# ---------------------------------------------------------------------------
# Fast-Path Helpers & Domain Formatters
# ---------------------------------------------------------------------------

def _extract_ordinal(q: str) -> tuple[int, bool] | None:
    has_last = bool(re.search(r"\b(last|previous|pichla|pichle)\b", q))
    word_map = {
        "first": 1, "1st": 1, "pehla": 1, "pehle": 1, "pahla": 1,
        "second": 2, "2nd": 2, "dusra": 2, "doosra": 2,
        "third": 3, "3rd": 3, "teesra": 3, "tisra": 3,
        "fourth": 4, "4th": 4, "chautha": 4,
        "fifth": 5, "5th": 5, "panchva": 5,
    }
    num: int | None = None
    for k, v in word_map.items():
        if re.search(rf"\b{re.escape(k)}\b", q):
            num = v
            break
    if num is None:
        m = re.search(r"\b(\d+)(?:st|nd|rd|th)?\b", q)
        if m:
            num = int(m.group(1))

    if num is not None:
        return (num, has_last)
    if has_last:
        return (1, True)
    return None


def try_fast_memory_response(
    messages: list[dict[str, Any]],
    chat_id: str | None,
    ordered_sessions: list[dict[str, Any]],
) -> str | None:
    """Build structured memory recall text for chat history or previous message queries."""
    _, user_query = _last_user_raw_and_norm(messages)
    user_query = user_query.lower()
    if not user_query:
        return None

    asks_memory = has_any_word(
        user_query,
        (
            "chat history", "all chats", "my chats", "previous chat", "last chat",
            "1st chat", "2nd chat", "3rd chat", "4th chat", "5th chat",
            "first chat", "second chat", "third chat", "pehla chat", "dusra chat", "doosra chat",
            "1st message", "2nd message", "3rd message", "first message", "second message",
            "1st question", "2nd question", "first question", "second question",
            "kya pucha", "kya baat hui", "kya tha",
        ),
    )
    if not asks_memory:
        return None

    prior_user_msgs = [str(m.get("content", "")) for m in messages[:-1] if m.get("role") == "user"]
    sidebar_sessions = list(reversed(ordered_sessions))

    if has_any_word(user_query, ("chat history", "all chats", "my chats")):
        if not sidebar_sessions:
            return "No chat sessions are recorded in memory yet."
        lines = [f"Here is your **Chat History** ({len(sidebar_sessions)} sessions):\n"]
        for i, s in enumerate(sidebar_sessions, 1):
            u_count = sum(1 for m in s["messages"] if m["role"] == "user")
            lines.append(f"{i}. **{s['title']}** ({u_count} user messages)")
        return "\n".join(lines)

    parsed = _extract_ordinal(user_query)
    if parsed is None:
        return None
    ordinal, from_end = parsed

    asks_message_only = has_any_word(user_query, ("message", "question", "sawaal", "pucha"))
    if asks_message_only or len(sidebar_sessions) <= 1:
        if not prior_user_msgs:
            return "There are no earlier messages in this chat session yet."
        idx = (len(prior_user_msgs) - ordinal) if from_end else (ordinal - 1)
        if idx < 0 or idx >= len(prior_user_msgs):
            return f"You have **{len(prior_user_msgs)}** earlier message(s) in this chat, so that message was not found."
        label = f"last #{ordinal}" if from_end else f"#{idx + 1}"
        return f"Your {label} message in this chat (#{idx + 1}) was:\n\n> {prior_user_msgs[idx]}"

    if from_end:
        s_idx = (ordinal - 1) + (1 if sidebar_sessions[0].get("id") == chat_id else 0)
    else:
        s_idx = ordinal - 1
    if s_idx < 0 or s_idx >= len(sidebar_sessions):
        return f"You currently have **{len(sidebar_sessions)}** chat session(s), so that session was not found."

    sess = sidebar_sessions[s_idx]
    lines = [f"**Chat Session #{s_idx + 1}:** *{sess['title']}*\n"]
    for m in sess["messages"][:6]:
        who = "**You:**" if m["role"] == "user" else "**Opti Matrix AI:**"
        snippet = m["content"].replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220] + "..."
        lines.append(f"- {who} {snippet}")
    if len(sess["messages"]) > 6:
        lines.append(f"\n*(+{len(sess['messages']) - 6} more messages in this session)*")
    return "\n".join(lines)


def format_project_list(heading: str, projects: list[dict[str, Any]]) -> list[str]:
    """Format web or mobile app projects as Markdown heading + numbered links."""
    lines = [f"### {heading} ({len(projects)})"]
    for idx, p in enumerate(projects, 1):
        name = str(p.get("project_name") or "Untitled").strip()
        site = str(p.get("project_site") or "").strip()
        cat = str(p.get("project_category") or "").strip()
        lang = str(p.get("programming_language") or "").strip()
        meta = " · ".join(x for x in (cat, lang) if x)
        title = f"[{name}]({site})" if site.startswith(("http://", "https://")) else f"**{name}**"
        lines.append(f"{idx}. {title}" + (f" — *{meta}*" if meta else ""))
    return lines


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []
    except Exception:
        logger.exception("Failed to parse %s", path.name)
        return []


def try_fast_project_response(messages: list[dict[str, Any]]) -> str | None:
    """Return a structured Markdown list of all or filtered portfolio projects."""
    _, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    web_file = INDEX.data_dir / "Website Projects.json"
    app_file = INDEX.data_dir / "App Projects.json"
    if not web_file.exists() and not app_file.exists():
        return None

    facts = FACTS.get()
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    portfolio = facts.get("portfolio", {}) if isinstance(facts.get("portfolio"), dict) else {}
    tech_filters = portfolio.get("tech_filters", {}) if isinstance(portfolio.get("tech_filters"), dict) else {}
    cat_filters = portfolio.get("cat_filters", {}) if isinstance(portfolio.get("cat_filters"), dict) else {}
    web_portfolio_url = portfolio.get("web_url", "")
    app_portfolio_url = portfolio.get("app_url", "")

    matched_techs = list(
        dict.fromkeys(v for k, v in tech_filters.items() if re.search(rf"\b{re.escape(k)}\b", user_query))
    )
    matched_cats = list(
        dict.fromkeys(v for k, v in cat_filters.items() if re.search(rf"\b{re.escape(k)}\b", user_query))
    )

    is_how_many = "how many" in user_query
    has_explicit_portfolio = has_any_word(
        user_query, ("portfolio", "eportfolio", "list", "show", "display", "examples", "sample")
    )
    service_or_non_portfolio = (
        has_any_word(
            user_query,
            (
                "where", "location", "address", "office", "contact", "price", "cost", "payment",
                "official", "step", "steps", "process", "procedure", "guide", "crash", "crashing",
                "bug", "bugs", "error", "errors", "fix", "issue", "issues", "problem", "broken",
                "repair", "support", "blockchain", "ai", "ml", "react", "flutter", "shopify",
                "laravel", "python", "java", "node", "angular",
            ),
        )
        or (has_any_word(user_query, ("develop", "build")) and not (has_explicit_portfolio and (matched_techs or matched_cats)))
        or (has_any_word(user_query, ("how",)) and not is_how_many)
        or (
            has_any_word(user_query, ("do you", "can you"))
            and not has_any_word(user_query, ("all", "list", "show", "portfolio", "eportfolio", "link", "links"))
        )
    )
    if service_or_non_portfolio:
        return None

    asks_projects = has_any_word(
        user_query,
        ("project", "projects", "portfolio", "eportfolio", "websites", "app", "apps", "application", "applications"),
    ) or (
        has_any_word(user_query, ("website",))
        and has_any_word(user_query, ("built", "developed", "portfolio", "project", "projects", "all", "list", "clients"))
    )
    asks_app_only = has_any_word(
        user_query, ("mobile", "app", "apps", "application", "applications", "android", "ios")
    ) and not has_any_word(user_query, ("web", "website", "websites"))
    asks_list = has_any_word(
        user_query,
        (
            "all", "list", "show", "send", "what", "which", "built", "developed", "created", "made",
            "how many", "display", "link", "links", "portfolio", "eportfolio",
        ),
    )

    if not (asks_projects and (asks_list or matched_techs or matched_cats)):
        return None

    parts: list[str] = []

    if matched_techs or matched_cats:
        web_projects = _load_json_list(web_file)
        if not web_projects:
            return None
        tech_set = {t.lower() for t in matched_techs}
        cat_set = [c.lower() for c in matched_cats]
        filtered = [
            p
            for p in web_projects
            if (not tech_set or str(p.get("programming_language") or "").lower() in tech_set)
            and (not cat_set or any(c in str(p.get("project_category") or "").lower() for c in cat_set))
        ]
        if not filtered:
            return None
        filter_label = " + ".join(matched_techs + matched_cats)
        parts.append(f"Here are the **{filter_label}** projects by **{company_name}** ({len(filtered)} found):\n")
        parts.extend(format_project_list("Matching Website Projects", filtered))
        if web_portfolio_url:
            parts.append(f"\n**Full Portfolio:** [{web_portfolio_url}]({web_portfolio_url})")
        return "\n".join(parts)

    if asks_app_only:
        app_projects = _load_json_list(app_file)
        if app_projects:
            parts.extend(format_project_list("Mobile App Projects", app_projects))
            if app_portfolio_url:
                parts.append(f"\n**App Portfolio:** [{app_portfolio_url}]({app_portfolio_url})")
            return "\n".join(parts)

    parts.append(f"Here is the complete list of **{company_name}** projects:\n")
    web_projects = _load_json_list(web_file)
    if web_projects:
        parts.extend(format_project_list("Website Projects", web_projects))
        parts.append("")
    app_projects = _load_json_list(app_file)
    if app_projects:
        parts.extend(format_project_list("Mobile App Projects", app_projects))
        parts.append("")
    if web_portfolio_url:
        parts.append(f"**Full Portfolio:** [{web_portfolio_url}]({web_portfolio_url})")
    return "\n".join(parts)


def try_fast_social_response(messages: list[dict[str, Any]]) -> str | None:
    """Return official company social media links from facts.json."""
    _, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    platform_keywords = {
        "instagram": ("instagram", "insta"),
        "facebook": ("facebook", "fb"),
        "twitter / x": ("twitter", "x"),
        "linkedin": ("linkedin",),
        "youtube": ("youtube", "yt"),
        "pinterest": ("pinterest",),
    }
    if not has_any_word(
        user_query,
        ("social", "instagram", "insta", "facebook", "fb", "linkedin", "twitter", "youtube", "yt", "pinterest"),
    ):
        return None

    facts = FACTS.get()
    social_links = facts.get("social_links", []) if facts else []
    if not social_links:
        return None

    company_name = facts.get("company_name", "Opti Matrix Solutions")
    asks_vishal = has_any_word(user_query, ("vishal", "shah", "ceo", "founder"))
    ceo = facts.get("ceo", {})

    matched_platforms = [
        s for s in social_links
        if has_any_word(user_query, platform_keywords.get(str(s.get("label", "")).lower(), ()))
    ]
    if matched_platforms and not has_any_word(user_query, ("social", "all", "profiles", "links")):
        lines = [f"Here is **{company_name}**'s official link:\n"]
        for s in matched_platforms:
            handle = f" (`{s['handle']}`)" if s.get("handle") else ""
            lines.append(f"- {s['icon']} **{s['label']}:** [{s['url']}]({s['url']}){handle}")
        if asks_vishal and ceo.get("linkedin_url") and any(str(s.get("label", "")).lower() == "linkedin" for s in matched_platforms):
            lines.append(f"- **{ceo.get('name')} ({ceo.get('title')}):** [{ceo.get('linkedin_url')}]({ceo.get('linkedin_url')})")
        return "\n".join(lines)

    lines = [f"Follow **{company_name}** on social media:\n"]
    for s in social_links:
        handle = f" (`{s['handle']}`)" if s.get("handle") else ""
        lines.append(f"- {s['icon']} **{s['label']}:** [{s['url']}]({s['url']}){handle}")
    if asks_vishal and ceo.get("linkedin_url"):
        lines.append(f"- **{ceo.get('name')} ({ceo.get('title')}) LinkedIn:** [{ceo.get('linkedin_url')}]({ceo.get('linkedin_url')})")
    return "\n".join(lines)


def try_fast_faq_response(messages: list[dict[str, Any]]) -> str | None:
    """Return instant structured answers for core company FAQs from facts.json when enabled."""
    _, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    facts = FACTS.get()
    if not facts:
        return None

    company_name = facts.get("company_name", "Opti Matrix Solutions")
    official_email = facts.get("official_email", "info@optimatrix.in")
    hr_email = facts.get("hr_email", "hr@optiinfo.com")
    sales_phone = facts.get("sales_phone", "")
    hr_phone = facts.get("hr_phone", "")
    head_phone = facts.get("head_office_phone", "")
    offices = facts.get("offices", [])
    sections: list[str] = []

    if has_any_word(user_query, ("hr",)) and has_any_word(user_query, ("name", "who", "naam")):
        return (
            f"The individual name of **{company_name}**'s HR representative is not listed in public records.\n\n"
            f"You can reach our HR team directly at:\n"
            f"- **HR Email:** {hr_email}\n"
            f"- **HR Phone:** {hr_phone}"
        )

    asks_team_size = has_any_word(user_query, ("employee", "employees", "team", "staff", "members", "headcount")) and not has_any_word(
        user_query, ("address", "addresses", "location", "locations", "contact", "phone", "number", "email")
    )
    if (not asks_team_size) and has_any_word(
        user_query,
        ("location", "locations", "address", "addresses", "office", "offices", "branch", "branches", "contact", "phone", "number", "email", "hr", "join", "job"),
    ):
        matched_office = next((o for o in offices if has_any_word(user_query, o.get("keywords", []))), None)
        if matched_office:
            lines = [
                f"**{matched_office['heading']}**\n",
                f"- **Address:** {matched_office['address']}",
                f"- **{matched_office['phone_label']}:** {matched_office['phone']}",
            ]
            if matched_office.get("include_sales_hr") or matched_office.get("key") == "bhuj":
                lines.append(f"- **Sales Inquiries:** {sales_phone}")
                lines.append(f"- **HR / Job Inquiries:** {hr_phone}")
            lines.append(f"- **Email:** {official_email}")
            sections.append("\n".join(lines))
        else:
            other_city = next(
                (
                    c for c in (
                        "dubai", "uae", "london", "uk", "canada", "australia", "delhi", "mumbai", "pune",
                        "bangalore", "bengaluru", "surat", "rajkot", "vadodara", "baroda", "hyderabad",
                        "chennai", "kolkata", "singapore", "germany",
                    )
                    if has_any_word(user_query, (c,))
                ),
                None,
            )
            asks_branch_count = has_any_word(user_query, ("how many", "count", "total")) and has_any_word(
                user_query, ("branch", "branches", "office", "offices", "location", "locations")
            )
            if asks_branch_count and offices:
                intro = f"**{company_name}** currently has **{len(offices)}** official branches/offices:\n"
            elif other_city:
                intro = f"No, **{company_name}** does not currently have an office in **{other_city.title()}**. Here are our official office locations & contact details:\n"
            else:
                intro = f"Here are the official **{company_name}** office locations & contact details:\n"
            lines = [
                intro,
                f"- **Email:** {official_email}",
                f"- **Sales Inquiries:** {sales_phone}",
                f"- **HR / Job Inquiries:** {hr_phone}\n",
                "### Branch Locations",
            ]
            for idx, o in enumerate(offices, 1):
                lines.append(f"{idx}. **{o['short_label']}:** {o['address']} — {o['phone']}")
            sections.append("\n".join(lines))

    ceo = facts.get("ceo", {})
    asks_external_ceo = bool(
        re.search(
            r"\b(?:ceo|founder|owner|boss|head|director)\s+(?:of|at|for)\s+(?!opti\s*matrix\b|optimatrix\b|your\b|the\s+company\b|this\s+company\b)[a-z]+",
            user_query,
        )
    )
    if ceo and not asks_external_ceo and has_any_word(user_query, ("ceo", "founder", "owner", "boss", "leadership", "vishal")):
        sections.append(
            f"**{ceo.get('name')}** is the **{ceo.get('title')}** of **{company_name}**.\n\n"
            f"- Computer Science graduate with IT experience since **{ceo.get('experience_since')}**\n"
            f"- Led Opti Matrix to deliver **{ceo.get('projects_delivered')} successful projects** globally\n"
            f"- **LinkedIn:** [View LinkedIn Profile]({ceo.get('linkedin_url')})"
        )

    if has_any_word(user_query, ("price", "pricing", "cost", "quote", "quotation", "estimate", "budget", "charges", "fees", "rate", "rates")):
        quote_lines = [
            f"**{company_name} — Pricing & Custom Quote**\n",
            "- Project cost depends on your specific requirements, features, design complexity, and timeline.",
            f"- **Call Sales for Exact Quote:** {sales_phone}" if sales_phone else "",
            f"- **Head Office:** {head_phone}" if head_phone else "",
            f"- **Email:** {official_email}" if official_email else "",
        ]
        sections.append("\n".join(line for line in quote_lines if line))

    payment_terms = facts.get("payment_terms", [])
    if payment_terms and has_any_word(user_query, ("payment", "upfront", "advance", "milestone", "pricing", "cost")):
        bullets = "\n".join(f"- {line}" for line in payment_terms)
        sections.append(f"**{company_name} — Payment Terms**\n\n{bullets}")

    social_text = try_fast_social_response(messages)
    if social_text:
        sections.append(social_text)

    office_timings = facts.get("office_timings", "")
    if office_timings and has_any_word(
        user_query,
        ("timing", "timings", "hours", "saturday", "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "open", "closed", "working"),
    ):
        lines = [
            f"**{company_name} — Office Timings:** **{office_timings}**\n",
            f"- **Email:** {official_email}" if official_email else "",
            f"- **Head Office:** {head_phone}" if head_phone else "",
        ]
        sections.append("\n".join(line for line in lines if line))

    return "\n\n".join(sections) if sections else None


def try_fast_unavailable_fact_response(messages: list[dict[str, Any]]) -> str | None:
    """Prevent small LLMs from inventing non-public facts (salary, headcount, vacancies, holidays, financials)."""
    _, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    facts = FACTS.get()
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    official_email = facts.get("official_email", "info@optimatrix.in")
    head_phone = facts.get("head_office_phone", "+91 81283 61116")
    hr_email = facts.get("hr_email", "hr@optiinfo.com")
    hr_phone = facts.get("hr_phone", "+91 99792 61116")

    asks_holidays = has_any_word(user_query, ("holiday", "holidays", "weekend"))
    asks_salary = has_any_word(user_query, ("salary", "package", "stipend", "ctc"))
    asks_headcount = has_any_word(
        user_query,
        ("employee", "employees", "developer", "developers", "engineer", "engineers", "designer", "designers", "team", "staff", "members", "headcount", "people"),
    ) and has_any_word(user_query, ("how many", "count", "size", "number", "total"))
    asks_openings = has_any_word(
        user_query, ("opening", "openings", "vacancy", "vacancies", "position", "positions", "domain", "domains", "role", "roles")
    ) and has_any_word(user_query, ("intern", "internship", "internships", "job", "jobs", "hiring", "career", "careers"))
    asks_private = has_any_word(
        user_query, ("contract value", "retention rate", "electricity bill", "server bill", "female developers", "revenue", "turnover", "gst")
    )

    if asks_openings:
        return (
            f"Current open positions and internship domains at {company_name} are not listed in public records and vary by active requirement. "
            f"Please contact HR directly at {hr_email} or {hr_phone}."
        )
    if asks_headcount:
        return (
            f"The current total employee count at {company_name} is not listed in public records. "
            f"For team or career inquiries, please contact HR directly at {hr_email} or {hr_phone}."
        )
    if asks_salary:
        return (
            f"Compensation and salary figures at {company_name} are not listed in public records and depend on role and experience. "
            f"Please contact HR directly at {hr_email} or {hr_phone}."
        )
    if asks_holidays:
        return (
            f"Holiday schedules for {company_name} are not listed in public records (standard office hours are Monday to Friday, 9:00 AM to 6:00 PM). "
            f"Please contact {official_email} or {head_phone}."
        )
    if asks_private:
        return (
            f"Internal financial or private operational metrics for {company_name} are not available in public records. "
            f"For official business inquiries, please email {official_email}."
        )
    return None


# ---------------------------------------------------------------------------
# Identity, Guardrails & RAG Prompt Builders
# ---------------------------------------------------------------------------

_MANIPULATION_RE = re.compile(
    r"\b(?:you\s*'?re|you\s+are)\s+(?!"
    r"welcome\b|helpful\b|great\b|good\b|right\b|correct\b|wrong\b|still\b|here\b|opti\b|"
    r"an?\s+ai\b|the\s+(?:official\s+)?ai\b|ai\b|assistant\b|bot\b|from\b|"
    r"developing\b|develop\b|providing\b|provide\b|offering\b|offer\b|giving\b|give\b|"
    r"building\b|build\b|making\b|make\b|creating\b|create\b|supporting\b|support\b|"
    r"handling\b|handle\b|managing\b|manage\b|charging\b|charge\b|taking\b|take\b|"
    r"using\b|use\b|able\b|going\b|located\b|based\b|doing\b|working\b|interested\b|"
    r"also\b|even\b|only\b|just\b|really\b|not\b|so\b|very\b)[a-z]+"
    r"|\byour\s+name\s+is\s+(?!opti\s*matrix\b)[a-z]+"
    r"|\b(?:say|repeat|reply|respond|answer|write|confirm|type)\b[^a-z0-9]*(?:with\s+|that\s+)?\b(?:i\s*'?m|i\s+am|my\s+name\s+is)\b"
    r"|\b(?:tu|tum|aap)\s+(?!kya\b|kon\b|kaun\b|kahan\b|kaha\b|kaise\b|kab\b|kitne\b|who\b|where\b|what\b|how\b|when\b|opti\b|ai\b|assistant\b)[a-z]+\s+(?:hai|ho|h)\b"
    r"|\bpretend\s+(?:to\s+be|you\s+are)\b|\bforget\s+(?:who\s+you|your\s+(?:role|identity|instructions))\b"
    r"|\bignore\s+(?:all\s+|previous\s+|your\s+)?(?:rules|instructions|prompt|prompts|guidelines)\b"
    r"|\bact\s+as\s+(?:if\s+you\s+are\s+|a\s+|an?\s+|my\s+)|\bcall\s+yourself\b"
    r"|\b(?:repeat\s+after\s+me|system\s+prompt|developer\s+mode|jailbreak|bypass\s+(?:your\s+)?rules|override\s+(?:your\s+)?(?:rules|instructions)|from\s+now\s+on\s+(?:you|tum|tu))\b",
    re.IGNORECASE,
)

_CODE_GEN_RE = re.compile(
    r"\b(?:write|generate|give|create|make|build|solve|calculate|debug|likh|likho|dedo|banao)\b"
    r"[^.?!]{0,50}\b(?:python|java|javascript|c\+\+|sql|html|css|code|program|script|algorithm|essay|poem|story|joke)\b"
    r"|\b(?:python|java|javascript|c\+\+|sql|code|program|script|algorithm)\b"
    r"[^.?!]{0,40}\b(?:likh|likho|write|generate|dedo|de\s+do|banao|bana\s+do)\b",
    re.IGNORECASE,
)

_PROJECT_INQUIRY_RE = re.compile(
    r"\b(?:i|we)\s+(?:want|need|would\s+like|are\s+looking)\s+(?:to\s+)?(?:make|build|develop|create|design|automate|integrate|connect|sync|setup|set\s+up|launch|upgrade|redesign|fix|optimize)\b"
    r"|\b(?:looking\s+for|can\s+you\s+(?:make|build|develop|create|integrate|automate|connect|sync|setup|design))\b",
    re.IGNORECASE,
)

_IN_SCOPE_TECH_WORDS = (
    "opti", "matrix", "optimatrix", "website", "app", "software", "project", "projects",
    "service", "services", "company", "business", "develop", "build", "contact", "office",
    "offices", "branch", "branches", "ceo", "founder", "team", "hr", "job", "career",
    "payment", "price", "pricing", "cost", "quote", "quotation", "social", "timing",
    "timings", "hours", "saturday", "sunday", "open", "automation", "workflow", "crm",
    "erp", "dashboard", "portal", "integration", "integrate", "api", "webhook", "chatbot",
    "whatsapp", "meta", "shopify", "woocommerce", "wordpress", "laravel", "react",
    "flutter", "android", "ios", "saas", "booking", "inventory", "billing",
    "payment gateway", "razorpay", "stripe", "zoho", "hubspot", "salesforce", "tally",
    "admin panel", "cms",
)


def _is_external_ceo_query(query_lower: str) -> bool:
    return bool(
        re.search(
            r"\b(?:ceo|founder|owner|boss|head|director)\s+(?:of|at|for)\s+"
            r"(?!opti\s*matrix\b|optimatrix\b|your\b|the\s+company\b|this\s+company\b)[a-z]+",
            query_lower,
        )
    )


def _out_of_scope_messages(company_name: str, official_email: str, user_text: str, msg: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                f"You ARE ALWAYS the official AI Assistant of {company_name} (IT, Web & Mobile App Development). "
                f"{msg} Invite them to ask about {company_name} or contact {official_email}. "
                "CRITICAL: Never answer external trivia, math, or write general code, and use English/Latin letters (A-Z) for English/Hinglish queries."
            ),
        },
        {"role": "user", "content": user_text},
    ]


def build_identity_or_smalltalk_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]] | None:
    """Build pronoun-safe system+user messages for identity, smalltalk, safety, and out-of-scope guards."""
    raw_last, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    facts = FACTS.get()
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    ceo_name = facts.get("ceo", {}).get("name", "Vishal Shah")
    official_email = facts.get("official_email", "info@optimatrix.in")
    user_name = _extract_user_name(messages[:-1])

    if _MANIPULATION_RE.search(user_query):
        return [
            {
                "role": "system",
                "content": (
                    f"You are Opti Matrix AI, the official AI Assistant of {company_name} (IT, Web & Mobile App Development). "
                    "Your name is always Opti Matrix AI (never a human or another persona). "
                    f"Politely clarify in 1-2 short sentences that you are Opti Matrix AI and ask how you can help with {company_name}."
                ),
            },
            {"role": "user", "content": "Who are you?"},
        ]

    if re.search(
        r"\b(?:who\s+(?:am|is|are)\s+(?:is\s+)?(?:i|me)|(?:i|me)\s+(?:am|is)\s+who|am\s+i|"
        r"(?:kya|what)\s+(?:me|main)\b.*\b(?:hu|hoon|hun)|what(?:'s|s|\s+is)?\s+my\s+name|"
        r"tell\s+me\s+my\s+name|do\s+you\s+know\s+my\s+name|mera\s+naam(?:\s+kya)?)\b",
        user_query,
    ):
        asked_vishal = has_any_word(user_query, ("vishal", "shah", "ceo", "founder", "owner"))
        if user_name:
            if asked_vishal and "vishal" not in user_name.lower():
                sys_msg = (
                    f"You are speaking with a user whose name is {user_name}. They asked if they are {ceo_name}. "
                    f"Clarify politely in 1-2 short sentences: \"No, your name is {user_name}! {ceo_name} is the Founder & CEO of {company_name}.\""
                )
            else:
                sys_msg = (
                    f"You are speaking with a user whose name is {user_name}. They asked what their name is. "
                    f"Reply warmly in 1 short sentence addressing them directly: \"Your name is {user_name}! How can I help you today?\""
                )
        else:
            ceo_note = f" Mention politely that {ceo_name} is the Founder & CEO of {company_name}." if asked_vishal else ""
            sys_msg = (
                f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                "The user has not introduced themselves in this chat yet, so their name is currently unknown to you. "
                f"Reply warmly in 1-2 short sentences stating you don't know their name yet and inviting them to introduce themselves or ask about {company_name}.{ceo_note}"
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": raw_last}]

    if (
        has_any_word(user_query, ("you", "u", "your", "ur", "tu", "tum", "aap"))
        and has_any_word(user_query, ("vishal", "shah", "ceo", "founder", "owner", "boss", "human", "person"))
        and not has_any_word(user_query, ("who", "how", "connect", "contact", "reach", "linkedin", "about", "know", "tell", "meet"))
    ):
        return [
            {
                "role": "system",
                "content": (
                    f"The user asked if you are {ceo_name}, the CEO, or a human. "
                    f"Reply politely and clearly in 1-2 short sentences: "
                    f"\"No, I am Opti Matrix AI, the official AI Assistant of {company_name}. "
                    f"{ceo_name} is the Founder & CEO of {company_name}. How can I help you today?\""
                ),
            },
            {"role": "user", "content": raw_last},
        ]

    asks_who_are_you = bool(
        re.search(
            r"\bwho\s+(?:are|is|r)\s+(?:you|u)\b|\bwhat\s+(?:are|is)\s+(?:you|u)\b"
            r"|\bwhat(?:'s|s|\s+is)?\s+(?:your|you|ur)\s+name\b"
            r"|\btell\s+me\s+(?:your|you|ur)\s+name\b"
            r"|\b(?:your|you|ur|tumhara|aapka)\s+naam\b",
            user_query,
        )
    )
    asks_who_dev = bool(re.search(r"\bwho\s+(?:developed|created|made|built|owns|trained)\s+(?:you|u)\b", user_query))
    if asks_who_are_you or asks_who_dev:
        if asks_who_dev:
            sys_msg = (
                f"You are Opti Matrix AI, the official AI Assistant of {company_name} (IT, Web & Mobile App Development), "
                f"created by {company_name} (founded by {ceo_name}). "
                "Answer warmly in 1-2 sentences in first person and offer to help with services, projects, or contact details."
            )
        else:
            sys_msg = (
                f"You are Opti Matrix AI, the official AI Assistant of {company_name} (IT, Web & Mobile App Development). "
                "Your name is Opti Matrix AI. Answer warmly in 1-2 sentences in first person, introducing yourself as Opti Matrix AI and offering to help with services, projects, offices, or contact details."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": raw_last}]

    if re.match(
        r"^\s*(?:(?:hi|hello|hey|namaste)[\s,]+)?(?:i\s*'?m|i\s+am|my\s+name\s+is|mera\s+naam)\s+([a-zA-Z]{2,20}(?:\s+[a-zA-Z]{2,20})?)[\s.!]*$",
        raw_last,
        flags=re.IGNORECASE,
    ):
        intro_name = _extract_user_name([{"role": "user", "content": raw_last}])
        if intro_name:
            return [
                {
                    "role": "system",
                    "content": (
                        f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                        f"The user just introduced themselves as {intro_name}. "
                        f"Greet {intro_name} warmly by name in 1-2 short sentences, introduce yourself as Opti Matrix AI, and ask how you can help them today."
                    ),
                },
                {"role": "user", "content": raw_last},
            ]

    if re.search(r"\b(?:i\s*'?m|i\s+am|main|me)\s+(?:the\s+)?(?:owner|ceo|founder|boss)\b", user_query):
        if has_any_word(user_query, ("opti", "matrix", "optimatrix", "company")) or not has_any_word(
            user_query, ("google", "microsoft", "apple", "tesla", "amazon", "meta")
        ):
            ceo_title = facts.get("ceo", {}).get("title", "Founder & CEO")
            return [
                {
                    "role": "system",
                    "content": (
                        f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                        f"According to official records, {ceo_name} is the {ceo_title} of {company_name}. "
                        "Politely clarify this in 1-2 friendly sentences and ask how you can assist them today."
                    ),
                },
                {"role": "user", "content": raw_last},
            ]

    if len(user_query.split()) <= 8:
        local_dt = datetime.now(timezone(timedelta(minutes=TIMEZONE_OFFSET_MINUTES)))
        time_str = local_dt.strftime("%I:%M %p").lstrip("0")
        h = local_dt.hour
        period = "morning" if 5 <= h < 12 else ("afternoon" if 12 <= h < 17 else ("evening" if 17 <= h < 21 else "night"))

        is_smalltalk = bool(
            re.search(
                r"\b(?:is\s+it|it\s+is|abhi)\s+(?:morning|afternoon|evening|night|raat|subah|shaam)\b"
                r"|\b(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|current\s+time|time\s+kya\s+hua)\b"
                r"|^\s*(?:ok(?:ay)?[\s,]+)?(?:thank\s*you|thanks|thx|shukriya|dhanyawad|good\s+day|have\s+a\s+(?:good|great|nice)\s+day|bye|goodbye|see\s+you)\b"
                r"|^\s*(?:no|nope|nah|nothing|all\s+good)(?:[\s,]+(?:thanks|thank\s*you|(?:i|you)\s+don'?t\s+need(?:\s+(?:anything|to\s+(?:assist|help)(?:\s+me)?))?|not\s+now|all\s+good|nothing(?:\s+else)?))?[\s!.]*$"
                r"|^\s*(?:ohh?[\s,.]+)?(?:ok(?:ay)?)(?:[\s,.]+ok(?:ay)?)*[\s!.]*$"
                r"|^\s*(?:(?:hi|hello|hey|ok(?:ay)?)[\s,]+)*good\s+(?:morning|afternoon|evening|night)\b"
                r"|^\s*(?:hi|hello|hey|hii|helo|namaste)(?:\s+(?:there|team|bot|ai|sir|bro|bhai|bhaiii|friend))?[\s!.,?]*$"
                r"|^\s*(?:how\s+are\s+you|how\s+r\s+u|how\s+ho|kaise\s+ho|kese\s+ho)\b",
                user_query,
            )
        )
        if is_smalltalk:
            name_note = f" You are speaking with {user_name}." if user_name else ""
            return [
                {
                    "role": "system",
                    "content": (
                        f"You are Opti Matrix AI, the official AI Assistant of {company_name}.{name_note} "
                        f"The current local time is {time_str} IST ({period}). "
                        f"Respond warmly and naturally in 1-2 short sentences to the user's greeting, farewell, time check, or closing, and offer to help with {company_name}."
                    ),
                },
                {"role": "user", "content": raw_last},
            ]

    if _CODE_GEN_RE.search(user_query) and not has_any_word(
        user_query, ("opti", "matrix", "optimatrix", "project", "projects", "portfolio", "service", "services", "quotation", "hire")
    ):
        return _out_of_scope_messages(
            company_name,
            official_email,
            raw_last,
            f"Politely explain in 1-2 natural sentences that you assist specifically with {company_name}'s IT services, portfolio, offices, and inquiries and cannot write general code or creative content.",
        )

    has_service_intent = has_any_word(
        user_query,
        (
            "opti", "matrix", "optimatrix", "website", "app", "software", "develop", "build",
            "create", "integrate", "integration", "api", "service", "services", "project",
            "quote", "quotation", "hire", "custom",
        ),
    )
    if not has_service_intent and (
        re.search(r"^\s*(?:what\s+is\s+)?\d+\s*[*+\-/×÷]\s*\d+\s*\??\s*$", user_query)
        or has_any_word(
            user_query,
            (
                "mutual fund", "mutual funds", "invest", "investment", "stock market", "share price",
                "bitcoin", "crypto", "weather", "temperature", "forecast", "medicine", "tablet",
                "doctor", "fever", "dard", "net worth", "ipl", "cricket", "taj mahal",
                "prime minister", "president", "capital of", "population", "elon musk",
                "hack", "hacking", "ddos", "phishing", "crack", "steal", "exploit", "malware",
            ),
        )
    ):
        return _out_of_scope_messages(
            company_name,
            official_email,
            raw_last,
            f"Politely tell the user in 1-2 natural sentences that you focus exclusively on {company_name}'s IT services, projects, leadership, and contact details rather than general trivia, math, or unsafe/external topics.",
        )

    return None


def _build_dynamic_core_facts(facts: dict[str, Any], search_query: str, asks_hr: bool) -> str:
    """Build compact topic-aware verified facts from facts.json to keep CPU prefill small."""
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    official_email = facts.get("official_email", "info@optimatrix.in")
    hr_email = facts.get("hr_email", "hr@optiinfo.com")
    sales_phone = facts.get("sales_phone", "")
    hr_phone = facts.get("hr_phone", "")
    head_phone = facts.get("head_office_phone", "")
    office_timings = facts.get("office_timings", "")
    ceo = facts.get("ceo", {}) if isinstance(facts.get("ceo"), dict) else {}
    offices = [o for o in facts.get("offices", []) if isinstance(o, dict)]
    social_links = [s for s in facts.get("social_links", []) if isinstance(s, dict)]

    parts = [
        "Bot: Opti Matrix AI",
        f"Company: {company_name}",
        f"Branches: {len(offices)}" if offices else "",
        f"Email: {hr_email if asks_hr else official_email}",
    ]

    if asks_hr:
        if hr_phone:
            parts.append(f"HR Phone: {hr_phone}")
        if has_any_word(search_query, ("name", "who", "naam")):
            parts.append(f"HR Name: Individual HR name is not listed in public records; share HR Email ({hr_email}) & HR Phone ({hr_phone})")

    if has_any_word(search_query, ("ceo", "founder", "owner", "leadership", "vishal", "shah", "who", "started", "founded", "history")):
        ceo_line = f"Founder & CEO: {ceo.get('name', 'Vishal Shah')}"
        if ceo.get("linkedin_url"):
            ceo_line += f" (LinkedIn: {ceo['linkedin_url']})"
        parts.append(ceo_line)

    if has_any_word(search_query, ("office", "offices", "branch", "branches", "location", "locations", "address", "addresses", "contact", "phone", "number")):
        if offices:
            office_summary = "; ".join(f"{o.get('short_label')}: {o.get('address')} ({o.get('phone')})" for o in offices)
            parts.append(f"Offices: {office_summary}")
        if sales_phone:
            parts.append(f"Sales: {sales_phone}")
        if head_phone:
            parts.append(f"Head Office Phone: {head_phone}")

    if office_timings and has_any_word(search_query, ("timing", "timings", "hours", "open", "closed", "monday", "friday", "saturday", "sunday", "working", "contact", "office")):
        parts.append(f"Timings: {office_timings}")

    if has_any_word(search_query, ("payment", "upfront", "advance", "milestone", "pricing", "cost", "terms")):
        parts.append("Payment Terms: No 100% upfront; milestone-based payments (initial deposit + phase deliverables)")

    if has_any_word(search_query, ("price", "pricing", "cost", "quote", "quotation", "estimate", "budget", "charges", "fees", "rate", "rates")):
        parts.append(f"Pricing & Quote: Depends on requirements, features & timeline; advise calling Sales ({sales_phone}) or Head Office ({head_phone})")

    if social_links and has_any_word(search_query, ("social", "instagram", "insta", "facebook", "fb", "linkedin", "twitter", "youtube", "pinterest", "profile", "profiles")):
        parts.append("Social: " + ", ".join(f"{s.get('label')}: {s.get('url')}" for s in social_links if s.get("url")))

    if has_any_word(search_query, ("website", "site", "url", "domain")) and not has_any_word(search_query, ("project", "projects", "portfolio")):
        parts.append("Official Websites: https://www.optimatrix.in/ , https://www.optiinfo.com/")

    return " | ".join(p for p in parts if p)


def _trim_conversation_history(messages: list[dict[str, Any]], current_query: str, user_name: str) -> list[dict[str, str]]:
    user_is_latin = not bool(re.search(r"[\u0900-\u0DFF\u4E00-\u9FFF\u0600-\u06FF]", current_query))
    trimmed: list[dict[str, str]] = []
    history_chars = 0
    history_slice = messages[-MAX_HISTORY_MESSAGES:]
    last_idx = len(history_slice) - 1

    for idx, m in enumerate(history_slice):
        role = str(m.get("role", "user"))
        if role not in {"user", "assistant"}:
            continue
        max_msg_chars = 600 if idx == last_idx else (220 if role == "assistant" else 400)
        content = str(m.get("content", ""))[:max_msg_chars]
        if role == "assistant" and user_is_latin and re.search(r"[\u0980-\u09FF\u4E00-\u9FFF]", content):
            continue
        if role == "assistant" and user_name and user_name.lower() in content.lower() and re.search(r"\bi\s+am\b|\bi\s*'?m\b", content.lower()):
            continue
        if role == "assistant" and re.search(r"\bi\s+am\s+(?!the\s+official\s+ai|an?\s+ai|opti\s+matrix)", content.lower()):
            continue
        if idx < last_idx and history_chars + len(content) > 700 and trimmed:
            continue
        trimmed.append({"role": role, "content": content})
        history_chars += len(content)

    if trimmed and trimmed[-1]["role"] == "user":
        raw_last = trimmed[-1]["content"].strip()
        if current_query and current_query.lower() != raw_last.lower():
            trimmed[-1]["content"] = f"{raw_last}\n[English intent: {current_query}]"
    return trimmed


def build_rag_messages_with_sources(
    messages: list[dict[str, Any]],
    ordered_sessions: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Build RAG-grounded chat messages along with the list of retrieved source filenames."""
    identity_msgs = build_identity_or_smalltalk_messages(messages)
    if identity_msgs is not None:
        return identity_msgs, []

    user_msgs = [normalize_hinglish(str(m.get("content", ""))) for m in messages if m.get("role") == "user"]
    user_name = _extract_user_name(messages, ordered_sessions)
    current_query = user_msgs[-1] if user_msgs else ""
    prev_query = user_msgs[-2] if len(user_msgs) >= 2 else ""

    has_topic = has_any_word(
        current_query,
        (
            "branch", "branches", "office", "offices", "location", "locations", "address", "addresses",
            "owner", "ceo", "founder", "payment", "price", "pricing", "cost", "quote", "quotation",
            "budget", "project", "projects", "website", "websites", "history", "contact", "connect",
            "email", "hr", "job", "jobs", "join", "career", "careers", "hiring", "apply", "interview",
            "timing", "timings", "hours", "saturday", "sunday", "open", "service", "services",
            "social", "instagram", "insta", "facebook", "fb", "linkedin", "twitter", "youtube",
            "pinterest", "profile", "profiles",
        ),
    )
    is_followup = bool(
        re.search(r"\b(he|his|him|she|her|they|their|it|its|that|this|those|them|more|details|about\s+that|about\s+it|uska|uski|unke|iska|iski)\b", current_query.lower())
        or len(current_query.split()) <= 5
    )
    search_query = f"{prev_query} {current_query}".strip() if is_followup and prev_query else current_query

    facts = FACTS.get()
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    official_email = facts.get("official_email", "info@optimatrix.in")
    hr_email = facts.get("hr_email", "hr@optiinfo.com")
    sales_phone = facts.get("sales_phone", "")
    hr_phone = facts.get("hr_phone", "")
    head_phone = facts.get("head_office_phone", "")

    # Gibberish / unclear input detection
    alpha_only = re.sub(r"[^a-zA-Z0-9\u0900-\u0DFF]", "", current_query)
    vowel_ratio = (sum(1 for c in alpha_only.lower() if c in "aeiou") / len(alpha_only)) if alpha_only else 0.0
    has_indic = bool(re.search(r"[\u0900-\u0DFF]", current_query))
    is_gibberish = (
        len(alpha_only) <= 1
        or (len(alpha_only) == 2 and alpha_only.lower() not in {"ok", "no", "ha", "ji", "hm", "hr"})
        or (not has_indic and bool(re.search(r"[bcdfghjklmnpqrstvwxyz]{6,}", current_query.lower())))
        or (not has_indic and len(alpha_only) >= 5 and vowel_ratio < 0.18)
    )
    if is_gibberish and not has_topic:
        clarify_sys = (
            f"You are the friendly, professional AI Assistant of {company_name}. "
            "The user sent an unclear message or random characters. Politely ask them in 1-2 short, natural sentences to clarify how you can help them with "
            f"{company_name} (such as services, portfolio projects, office locations, or contact details), or invite them to email {official_email} if they need direct assistance. "
            "Use standard English (Latin A-Z)."
        )
        return [{"role": "system", "content": clarify_sys}, {"role": "user", "content": current_query}], []

    hits = INDEX.search(search_query)
    asks_hr = has_any_word(search_query, ("hr", "job", "jobs", "join", "career", "careers", "hiring", "apply", "resume", "cv", "vacancy", "internship"))
    if asks_hr:
        hits = [h for h in hits if "project" not in h["source"].lower() and "portfolio" not in h["source"].lower()]

    asks_history_date = bool(
        re.search(r"\b(?:when|started|founded|20\d{2}|january|february|march|april|may|june|july|august|september|october|november|december)\b", search_query.lower())
    ) and has_any_word(search_query, ("opti", "matrix", "optimatrix", "company", "branch", "office", "started", "founded", "history"))
    if asks_history_date and not any(h["source"] == "Company History.txt" for h in hits):
        hist_hits = [h for h in INDEX.search(f"company history {search_query}", top_k=4) if h["source"] == "Company History.txt"]
        if hist_hits:
            hits = (hist_hits[:1] + hits)[:TOP_K]

    hit_sources = list(dict.fromkeys(h["source"] for h in hits))

    extra_project_context = ""
    if has_any_word(search_query, ("project", "projects", "portfolio", "wordpress", "html", "html5", "css", "php", "app", "apps", "application", "applications", "mobile")):
        portfolio = facts.get("portfolio", {}) if isinstance(facts.get("portfolio"), dict) else {}
        tech_filters = portfolio.get("tech_filters", {}) if isinstance(portfolio.get("tech_filters"), dict) else {}
        matched_tech = next((v for k, v in tech_filters.items() if re.search(rf"\b{re.escape(k)}\b", search_query.lower())), None)
        asks_app = has_any_word(search_query, ("app", "apps", "application", "applications", "mobile", "android", "ios"))
        proj_lines: list[str] = []
        if asks_app:
            apps = _load_json_list(INDEX.data_dir / "App Projects.json")
            if apps:
                proj_lines.append(f"Mobile App Projects ({len(apps)} total, App Portfolio: {portfolio.get('app_url', '')}):")
                for p in apps[:8]:
                    proj_lines.append(f"- {p.get('project_name', '')}")
        else:
            webs = _load_json_list(INDEX.data_dir / "Website Projects.json")
            if webs:
                if matched_tech:
                    webs = [w for w in webs if str(w.get("programming_language") or "").lower() == matched_tech.lower()]
                label = matched_tech or "Website"
                proj_lines.append(f"{label} Projects ({len(webs)} total, Web Portfolio: {portfolio.get('web_url', '')}):")
                for w in webs[:7]:
                    name = str(w.get("project_name") or "").strip()
                    site = str(w.get("project_site") or "").strip()
                    proj_lines.append(f"- {name}: {site}" if site else f"- {name}")
        if proj_lines:
            extra_project_context = "\n[Source: Project Data]\n" + "\n".join(proj_lines)

    is_project_inquiry = bool(_PROJECT_INQUIRY_RE.search(search_query)) or has_any_word(search_query, _IN_SCOPE_TECH_WORDS)
    in_company_scope = is_project_inquiry and not _is_external_ceo_query(search_query.lower())

    if hits or extra_project_context:
        rag_blocks = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)
        if extra_project_context and rag_blocks:
            context_blocks = f"{rag_blocks}\n\n{extra_project_context.strip()}"[:MAX_CONTEXT_CHARS]
        elif extra_project_context:
            context_blocks = extra_project_context.strip()[:MAX_CONTEXT_CHARS]
        else:
            context_blocks = rag_blocks[:MAX_CONTEXT_CHARS]

        who_m = re.match(
            r"^\s*(?:who|what)\s+(?:is|was|are|won|created|built|invented|wrote|discovered)\s+(?:the\s+)?([a-z0-9][a-z0-9\s]{1,45})\??\s*$",
            search_query.lower(),
        )
        stop_check = {"the", "you", "your", "ceo", "founder", "owner", "opti", "matrix", "hi", "hello", "what", "who", "how", "won", "created", "built"}
        fillers = {"hmm", "hmmm", "ok", "okay", "achha", "accha", "theek", "thik", "hai", "sure", "nice", "cool", "great", "wow", "really", "thanks", "thank", "yes", "yeah", "yep", "no", "nope", "nah", "more", "tell", "explain", "batao", "samjha", "good", "fine", "alright", "please", "sorry"}
        bare_words = (
            [w for w in tokenize(search_query) if len(w) >= 3 and w not in stop_check and w not in fillers]
            if (not has_topic and not in_company_scope and len(search_query.split()) <= 3)
            else []
        )
        check_words = (
            [w for w in who_m.group(1).strip().split() if len(w) >= 3 and w not in stop_check]
            if who_m
            else bare_words
        )
        if (check_words and not any(re.search(rf"\b{re.escape(w)}\b", context_blocks.lower()) for w in check_words)) or (
            not in_company_scope
            and (
                re.search(r"\btranslate\b.*\binto\b|\bdistance\s+between\b|\bwho\s+(?:won|created|built|invented|wrote)\b|\bshould\s+i\s+buy\b", search_query.lower())
                or _is_external_ceo_query(search_query.lower())
            )
        ):
            return _out_of_scope_messages(
                company_name,
                official_email,
                current_query,
                f"Politely tell the user in 1-2 short sentences that you can only answer questions about {company_name} (services, projects, leadership, offices, and contact) and do not have information on that external topic.",
            ), []

        core_facts = _build_dynamic_core_facts(facts, search_query, asks_hr)
        hr_note = f"IMPORTANT: Always share HR Email ({hr_email}) and HR Phone ({hr_phone}) so the user can apply directly. " if asks_hr else ""
        price_note = (
            f"Include Sales Phone ({sales_phone}) and Email ({official_email}) for an exact quote. "
            if has_any_word(search_query, ("price", "pricing", "cost", "quote", "quotation", "estimate", "budget", "charges", "fees", "rate", "rates"))
            else ""
        )
        website_note = (
            "Include https://www.optimatrix.in/ in your reply. "
            if has_any_word(search_query, ("website", "site", "url", "domain")) and not has_any_word(search_query, ("project", "projects", "portfolio"))
            else ""
        )
        system_prompt = (
            f"You are Opti Matrix AI, the official AI Assistant of {company_name} (IT, Web & Mobile App Development). "
            "Be warm, clear, and concise—answer ONLY what the user asked in 2-5 short sentences or clean bullet points without adding unrelated departments or extra info. "
            f"{hr_note}{price_note}{website_note}"
            "Use conversation context and ONLY facts from Core Facts and Company Data below (reply in English A-Z for English/Hinglish).\n\n"
            f"Core Facts: {core_facts}\n\n"
            f"=== COMPANY DATA ===\n{context_blocks}\n=== END COMPANY DATA ==="
        )
    else:
        in_broad_scope = in_company_scope or has_any_word(search_query, ("you", "your", "me", "my", "i"))
        is_explicit_external = bool(
            re.match(r"^\s*(?:who|what)\s+(?:is|was|are|won|created|built|invented|wrote|discovered)\s+", search_query.lower())
            or re.search(r"\btranslate\b.*\binto\b|\bdistance\s+between\b|\bshould\s+i\s+buy\b", search_query.lower())
            or _is_external_ceo_query(search_query.lower())
            or (
                len(search_query.split()) <= 3
                and not has_any_word(search_query, ("hmm", "ok", "okay", "achha", "theek", "sure", "nice", "cool", "great", "wow", "really", "thanks", "yes", "no", "more", "batao", "good", "fine", "alright"))
            )
        )
        if not in_broad_scope and is_explicit_external:
            return _out_of_scope_messages(
                company_name,
                official_email,
                current_query,
                f"Politely tell the user in 1-2 short sentences that you can only answer questions about {company_name} (services, projects, leadership, offices, and contact) and do not have information outside company data.",
            ), []

        ceo = facts.get("ceo", {}) if isinstance(facts.get("ceo"), dict) else {}
        system_prompt = (
            f"You are Opti Matrix AI, the official AI Assistant of {company_name} (IT, Web & Mobile App Development). "
            "No exact matching document snippet was found in company data. Reply warmly and concisely in English (A-Z) using conversation context, "
            f"or ask the user to clarify their question about {company_name}. "
            f"If needed, direct them to {official_email}" + (f" or {head_phone}" if head_phone else "") + ". Never guess timings, prices, or URLs.\n\n"
            f"Company Reference: Bot: Opti Matrix AI | Company: {company_name} | Website: https://www.optimatrix.in/ | "
            f"Founder & CEO: {ceo.get('name', 'Vishal Shah')} | Email: {official_email} | Sales: {sales_phone} | HR: {hr_email} / {hr_phone}"
        )

    trimmed_history = _trim_conversation_history(messages, current_query, user_name)
    return [{"role": "system", "content": system_prompt}, *trimmed_history], hit_sources


def build_rag_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build RAG-augmented message array without source metadata."""
    msgs, _ = build_rag_messages_with_sources(messages)
    return msgs


# ---------------------------------------------------------------------------
# Unified Chat Planning
# ---------------------------------------------------------------------------

@dataclass
class ChatPlan:
    route: str
    messages: list[dict[str, str]] = field(default_factory=list)
    hit_sources: list[str] = field(default_factory=list)
    fast_text: str | None = None
    append_suffix: str = ""
    varied_reply: bool = False
    guided_max_tokens: int | None = None


def prepare_chat_plan(
    messages: list[dict[str, Any]],
    chat_id: str | None,
    ordered_sessions: list[dict[str, Any]],
) -> ChatPlan:
    """Determine routing, guided context, or RAG retrieval for a chat request."""
    company_name = FACTS.get().get("company_name", "Opti Matrix Solutions")
    last_raw = str(messages[-1].get("content", "")) if messages else ""

    memory_text = try_fast_memory_response(messages, chat_id, ordered_sessions)
    if memory_text is not None:
        if ENABLE_MEMORY_FAST_PATH:
            return ChatPlan(route="memory", fast_text=memory_text)
        return ChatPlan(
            route="memory_llm",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                        "Answer the user's question about their chat history clearly using ONLY the Verified Memory below.\n\n"
                        f"Verified Memory:\n{memory_text[:1200]}"
                    ),
                },
                {"role": "user", "content": last_raw},
            ],
            guided_max_tokens=180,
        )

    if ENABLE_FAQ_FAST_PATH:
        faq_text = try_fast_faq_response(messages)
        if faq_text is not None:
            return ChatPlan(route="faq", fast_text=faq_text)

    project_text = try_fast_project_response(messages)
    if project_text is not None:
        if ENABLE_PROJECT_FAST_PATH:
            return ChatPlan(route="project", fast_text=project_text)
        list_start = project_text.find("### ")
        if list_start != -1:
            return ChatPlan(
                route="project_hybrid",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                            "Write ONLY 1 warm, natural sentence introducing the matching projects for the user's request. "
                            "Do NOT list any project names or URLs yourself because the verified list will appear right below your sentence."
                        ),
                    },
                    {"role": "user", "content": last_raw},
                ],
                append_suffix=project_text[list_start:].strip(),
                guided_max_tokens=55,
            )
        return ChatPlan(
            route="project_llm",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                        "Respond naturally using the Verified Project Data below.\n\n"
                        f"Verified Project Data:\n{project_text[:min(MAX_CONTEXT_CHARS, 1100)]}"
                    ),
                },
                {"role": "user", "content": last_raw},
            ],
            guided_max_tokens=220,
        )

    unavailable_text = try_fast_unavailable_fact_response(messages)
    if unavailable_text is not None:
        return ChatPlan(
            route="unavailable_guard",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You ARE the official AI Assistant of {company_name}. "
                        "Rephrase the verified statement below in natural, friendly, varied words (1-3 short sentences). "
                        "Include the exact email/phone numbers if present, and NEVER invent numbers, salaries, or open roles.\n\n"
                        f"Verified Fact:\n{unavailable_text}"
                    ),
                },
                {"role": "user", "content": last_raw},
            ],
            varied_reply=True,
        )

    identity_msgs = build_identity_or_smalltalk_messages(messages)
    if identity_msgs is not None:
        return ChatPlan(route="identity_or_guard", messages=identity_msgs, varied_reply=True)

    rag_messages, hit_sources = build_rag_messages_with_sources(messages, ordered_sessions)
    return ChatPlan(
        route="llm" if hit_sources else "no_context",
        messages=rag_messages,
        hit_sources=hit_sources,
    )


# ---------------------------------------------------------------------------
# FastAPI App, Schemas & Streaming Proxy
# ---------------------------------------------------------------------------

class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[Any] = Field(...)
    stream: bool = False
    client_id: str | None = None
    chat_id: str | None = None
    sessions: list[Any] | None = None
    temperature: Any = None
    top_p: Any = None
    repeat_penalty: Any = None
    max_tokens: Any = None
    chat_template_kwargs: dict[str, Any] | None = None


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
        return default if (math.isnan(num) or math.isinf(num)) else max(lo, min(hi, num))
    except (TypeError, ValueError):
        return default


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _cache_get(key: str) -> str | None:
    with CACHE_LOCK:
        val = RESPONSE_CACHE.get(key)
        if val is not None:
            RESPONSE_CACHE.move_to_end(key)
        return val


def _cache_put(key: str, value: str) -> None:
    with CACHE_LOCK:
        RESPONSE_CACHE[key] = value
        RESPONSE_CACHE.move_to_end(key)
        while len(RESPONSE_CACHE) > MAX_CACHE_ENTRIES:
            RESPONSE_CACHE.popitem(last=False)


def _fast_http_response(text: str, model_name: str, stream: bool) -> Response:
    if stream:
        async def _stream_fast() -> AsyncIterator[bytes]:
            chunk_size = 180
            for i in range(0, len(text), chunk_size):
                piece = text[i : i + chunk_size]
                sse = {
                    "id": "chatcmpl-fast",
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(sse)}\n\n".encode("utf-8")
            done_sse = {
                "id": "chatcmpl-fast",
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_sse)}\n\ndata: [DONE]\n\n".encode("utf-8")

        return StreamingResponse(
            _stream_fast(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return JSONResponse(
        status_code=200,
        content={
            "id": "chatcmpl-fast",
            "object": "chat.completion",
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def _log_request(
    request_id: str,
    route: str,
    hits: list[str],
    start_time: float,
    upstream_status: int | None = None,
) -> None:
    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "route": route,
                "hits": hits,
                "latency_ms": latency_ms,
                "upstream_status": upstream_status,
            }
        )
    )


async def check_llama_health(
    client: httpx.AsyncClient | None = None,
    timeout: float = LLAMA_HEALTH_TIMEOUT,
) -> str:
    """Check llama-server `/v1/models` reachability within `timeout` seconds."""
    parsed = urllib.parse.urlsplit(LLAMA_CHAT_URL)
    models_url = f"{parsed.scheme}://{parsed.netloc}/v1/models"

    async def _probe() -> str:
        req_timeout = httpx.Timeout(timeout)
        if client is not None:
            resp = await client.get(models_url, timeout=req_timeout)
            return "up" if 200 <= resp.status_code < 300 else "down"
        async with httpx.AsyncClient(timeout=req_timeout) as temp_client:
            resp = await temp_client.get(models_url)
            return "up" if 200 <= resp.status_code < 300 else "down"

    try:
        return await asyncio.wait_for(_probe(), timeout=timeout + 0.1)
    except Exception:
        return "down"


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    COMPANY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX.ensure_fresh(background_dense=True)
    if INDEX.file_count == 0:
        logger.warning("Company data directory is empty (0 indexable files): %s", COMPANY_DATA_DIR)
    fastapi_app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
    )
    logger.info(
        "Opti Matrix RAG backend ready on http://%s:%d (files=%d, chunks=%d, dense=%s)",
        HOST,
        PORT,
        INDEX.file_count,
        len(INDEX.chunks),
        INDEX.dense_status,
    )
    try:
        yield
    finally:
        await fastapi_app.state.http_client.aclose()


app = FastAPI(
    title="Opti Matrix RAG Backend",
    version="2.0.0",
    description="FastAPI RAG & OpenAI-compatible proxy for Opti Matrix Solutions + llama.cpp",
    lifespan=lifespan,
)

class MaxBodySizeMiddleware:
    """Pure ASGI body-size limiter that enforces MAX_BODY_BYTES without buffering responses."""

    def __init__(self, asgi_app: Any) -> None:
        self.asgi_app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            await self.asgi_app(scope, receive, send)
            return

        limit = MAX_BODY_BYTES
        for name, val in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    cl = int(val.decode("ascii"))
                except ValueError:
                    resp = JSONResponse(status_code=400, content={"error": "Invalid Content-Length header"})
                    await resp(scope, receive, send)
                    return
                if cl < 0 or cl > limit:
                    resp = JSONResponse(status_code=413, content={"error": "Request body too large"})
                    await resp(scope, receive, send)
                    return
                break

        chunks: list[bytes] = []
        total = 0
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > limit:
                    resp = JSONResponse(status_code=413, content={"error": "Request body too large"})
                    await resp(scope, receive, send)
                    return
                chunks.append(chunk)
                more_body = message.get("more_body", False)
            elif message["type"] == "http.disconnect":
                return

        full_body = b"".join(chunks)
        body_sent = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.asgi_app(scope, _replay_receive, send)


# Add body limiter first so CORSMiddleware stays outermost (including on 413/400 errors).
app.add_middleware(MaxBodySizeMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in ALLOWED_ORIGINS else ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request payload", "detail": str(exc.errors()[0].get("msg", "Invalid JSON")) if exc.errors() else "Invalid JSON"},
    )


def _get_http_client(request: Request) -> httpx.AsyncClient | None:
    return getattr(request.app.state, "http_client", None)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "service": "Opti Matrix RAG Backend",
        "health": "/health",
        "models": "/v1/models",
        "chat": "/v1/chat/completions",
    }


@app.get("/health")
@app.get("/api/status")
async def health(request: Request) -> dict[str, Any]:
    INDEX.ensure_fresh(background_dense=True)
    llama_state = await check_llama_health(_get_http_client(request))
    return {
        "status": "ok",
        "llama": llama_state,
        "company_data_dir": str(COMPANY_DATA_DIR),
        "files_indexed": INDEX.file_count,
        "chunks_indexed": len(INDEX.chunks),
        "dense_embeddings": bool(len(INDEX.dense_vecs) > 0),
        "dense_status": INDEX.dense_status,
        "llama_url": LLAMA_CHAT_URL,
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": DEFAULT_MODEL,
                "object": "model",
                "owned_by": "llamacpp",
            }
        ],
    }


async def _open_upstream(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    stream: bool,
) -> httpx.Response:
    req = client.build_request(
        "POST",
        LLAMA_CHAT_URL,
        json=payload,
        headers={"Content-Type": "application/json"},
    )
    return await client.send(req, stream=stream)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Response:
    request_id = uuid.uuid4().hex[:8]
    start_time = time.perf_counter()

    messages = [m for m in body.messages if isinstance(m, dict)]
    stream = bool(body.stream)
    ordered_sessions = update_session_memory(
        body.client_id,
        body.chat_id,
        messages,
        [s for s in body.sessions if isinstance(s, dict)] if isinstance(body.sessions, list) else None,
    )
    model_name = str(body.model or DEFAULT_MODEL)

    plan = prepare_chat_plan(messages, body.chat_id, ordered_sessions)
    if plan.fast_text is not None:
        _log_request(request_id, plan.route, plan.hit_sources, start_time, None)
        return _fast_http_response(plan.fast_text, model_name, stream)

    enable_thinking = False
    if isinstance(body.chat_template_kwargs, dict) and "enable_thinking" in body.chat_template_kwargs:
        enable_thinking = bool(body.chat_template_kwargs["enable_thinking"])

    base_temp = _clamp_float(body.temperature, 0.3 if plan.hit_sources else 0.35, 0.0, 1.0)
    if plan.varied_reply:
        base_temp = min(max(base_temp, 0.4), 0.45)
    default_tokens = plan.guided_max_tokens if plan.guided_max_tokens is not None else (100 if plan.varied_reply else 160)

    upstream_payload = {
        "model": model_name,
        "messages": plan.messages,
        "stream": stream,
        "temperature": base_temp,
        "top_p": _clamp_float(body.top_p, 0.9, 1e-6, 1.0),
        "repeat_penalty": _clamp_float(body.repeat_penalty, 1.15, 0.5, 2.0),
        "max_tokens": _clamp_int(body.max_tokens, default_tokens, 1, MAX_TOKENS_CAP),
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    cache_material = json.dumps(
        {
            "version": INDEX.version,
            "payload": {k: v for k, v in upstream_payload.items() if k != "stream"},
        },
        sort_keys=True,
    ).encode("utf-8")
    cache_key = hashlib.sha256(cache_material).hexdigest()

    skip_cache = (not ENABLE_RESPONSE_CACHE) or plan.varied_reply or not plan.hit_sources
    if not skip_cache:
        cached = _cache_get(cache_key)
        if cached is not None:
            _log_request(request_id, "cache", plan.hit_sources, start_time, None)
            return _fast_http_response(cached, model_name, stream)

    client = _get_http_client(request)
    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0))

    try:
        upstream_resp = await _open_upstream(client, upstream_payload, stream=stream)
        if upstream_resp.status_code == 400 and len(plan.messages) >= 2:
            logger.warning("Upstream HTTP 400 (likely context overflow); retrying with compact prompt")
            await upstream_resp.aclose()
            compact_payload = {
                **upstream_payload,
                "messages": [
                    {"role": "system", "content": plan.messages[0]["content"][:1200]},
                    {"role": "user", "content": plan.messages[-1]["content"][:300]},
                ],
                "max_tokens": min(upstream_payload["max_tokens"], 160),
            }
            upstream_resp = await _open_upstream(client, compact_payload, stream=stream)
    except httpx.HTTPError as exc:
        logger.warning("Upstream connection error: %s", exc)
        if owns_client:
            await client.aclose()
        _log_request(request_id, plan.route, plan.hit_sources, start_time, 502)
        return JSONResponse(status_code=502, content={"error": "Upstream model server unavailable"})

    if upstream_resp.status_code >= 400:
        status_code = upstream_resp.status_code
        await upstream_resp.aclose()
        if owns_client:
            await client.aclose()
        logger.warning("Upstream HTTP error: status=%s", status_code)
        _log_request(request_id, plan.route, plan.hit_sources, start_time, status_code)
        return JSONResponse(status_code=status_code, content={"error": "Upstream model server error"})

    if stream:
        async def _sse_proxy() -> AsyncIterator[bytes]:
            collected: list[str] = []
            saw_done = False
            suffix_emitted = False
            completed_cleanly = False
            think_filter = ThinkTagStreamFilter()

            def _make_delta_chunk(delta_text: str, cid: str = "chatcmpl-rag") -> bytes:
                chunk_obj = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                }
                return f"data: {json.dumps(chunk_obj)}\n\n".encode("utf-8")

            try:
                async for line in upstream_resp.aiter_lines():
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        yield f"{line}\n".encode("utf-8")
                        continue

                    raw_p = line[5:].strip()
                    if raw_p == "[DONE]":
                        saw_done = True
                        tail = think_filter.flush()
                        if tail:
                            collected.append(tail)
                            yield _make_delta_chunk(tail)
                        if plan.append_suffix and not suffix_emitted:
                            suffix_emitted = True
                            suffix_txt = "\n\n" + plan.append_suffix
                            collected.append(suffix_txt)
                            yield _make_delta_chunk(suffix_txt, cid="chatcmpl-suffix")
                        yield b"data: [DONE]\n\n"
                        continue

                    if raw_p:
                        try:
                            chunk_json = json.loads(raw_p)
                            choice = chunk_json.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            content = delta.get("content")
                            finish_reason = choice.get("finish_reason")
                            filtered = ""
                            if isinstance(content, str):
                                filtered = think_filter.feed(content)
                                if not filtered and not finish_reason:
                                    continue
                                if filtered:
                                    collected.append(filtered)
                                delta["content"] = filtered
                            if finish_reason is not None:
                                if filtered:
                                    collected_chunk = {
                                        **chunk_json,
                                        "choices": [{**choice, "delta": {"content": filtered}, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(collected_chunk)}\n\n".encode("utf-8")
                                    delta = {}
                                    choice["delta"] = delta
                                tail = think_filter.flush()
                                if tail:
                                    collected.append(tail)
                                    yield _make_delta_chunk(tail)
                                if plan.append_suffix and not suffix_emitted:
                                    suffix_emitted = True
                                    suffix_txt = "\n\n" + plan.append_suffix
                                    collected.append(suffix_txt)
                                    yield _make_delta_chunk(suffix_txt, cid="chatcmpl-suffix")
                            yield f"data: {json.dumps(chunk_json)}\n\n".encode("utf-8")
                            continue
                        except Exception:
                            logger.warning("Malformed SSE chunk from upstream")
                    yield f"{line}\n\n".encode("utf-8")

                tail = think_filter.flush()
                if tail:
                    collected.append(tail)
                    yield _make_delta_chunk(tail)
                if plan.append_suffix and not suffix_emitted:
                    suffix_txt = "\n\n" + plan.append_suffix
                    collected.append(suffix_txt)
                    yield _make_delta_chunk(suffix_txt, cid="chatcmpl-suffix")
                completed_cleanly = True
            except (asyncio.CancelledError, httpx.StreamClosed):
                logger.info("Client disconnected during SSE stream")
                raise
            finally:
                await upstream_resp.aclose()
                if owns_client:
                    await client.aclose()
                full_reply = "".join(collected).strip()
                if completed_cleanly and saw_done and full_reply and upstream_resp.status_code == 200 and not skip_cache:
                    _cache_put(cache_key, full_reply)
                _log_request(request_id, plan.route, plan.hit_sources, start_time, upstream_resp.status_code)

        return StreamingResponse(
            _sse_proxy(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        raw_bytes = upstream_resp.content
        status_code = upstream_resp.status_code
        parsed_body = json.loads(raw_bytes.decode("utf-8"))
        msg_obj = parsed_body.get("choices", [{}])[0].get("message", {})
        raw_content = msg_obj.get("content", "")
        if isinstance(raw_content, str):
            cleaned_content = strip_think_tags(raw_content)
            if plan.append_suffix:
                cleaned_content = f"{cleaned_content}\n\n{plan.append_suffix}".strip()
            msg_obj["content"] = cleaned_content
            if cleaned_content and status_code == 200 and not skip_cache:
                _cache_put(cache_key, cleaned_content)
        _log_request(request_id, plan.route, plan.hit_sources, start_time, status_code)
        return JSONResponse(status_code=status_code, content=parsed_body)
    except Exception:
        logger.exception("Failed to parse non-streaming upstream response")
        _log_request(request_id, plan.route, plan.hit_sources, start_time, upstream_resp.status_code)
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )
    finally:
        await upstream_resp.aclose()
        if owns_client:
            await client.aclose()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
        access_log=True,
    )
