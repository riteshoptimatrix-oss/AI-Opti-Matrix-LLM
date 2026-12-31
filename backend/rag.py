"""
Hybrid RAG indexing, chunking, Hinglish normalization, `<think>` filtering, and disk-cached embeddings.
"""

from __future__ import annotations

from collections import Counter
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

import config as cfg

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


BROKEN_URL_RE = re.compile(r"\b(https?)\s*:\s*//", re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)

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
    (r"\b(iska|iski|iske)\b", "its"),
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
        if len(para) > cfg.CHUNK_MAX_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_paragraph(para, cfg.CHUNK_MAX_CHARS, cfg.CHUNK_OVERLAP_CHARS))
        elif not current:
            current = para
        elif len(current) + 2 + len(para) <= cfg.CHUNK_MAX_CHARS:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            tail = ""
            if len(current) > cfg.CHUNK_OVERLAP_CHARS:
                raw_tail = current[-cfg.CHUNK_OVERLAP_CHARS:]
                cut_candidates = [i for i in (raw_tail.find(" "), raw_tail.find("\n")) if i != -1]
                tail = raw_tail[min(cut_candidates) + 1 :] if cut_candidates else ""
            candidate = f"{tail}\n\n{para}".strip() if tail else para
            current = candidate if len(candidate) <= cfg.CHUNK_MAX_CHARS else para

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


def normalize_hinglish(text: str) -> str:
    """Normalize Hinglish query tokens and domain typos while leaving standard English unchanged."""
    out = text.strip()
    for pattern, repl in HINGLISH_REPLACEMENTS:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)

    def _fix_typo(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if len(low) < 4 or low in cfg.STOPWORDS or low in TYPO_CORRECTION_VOCAB or low in NON_TYPO_WORDS:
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
            cfg.logger.info("Dense embedding model %s unavailable; using BM25 + char-trigram hybrid", model_id)
            return None


def _dense_cache_key(model_id: str, sig: tuple[tuple[str, float, int], ...]) -> str:
    payload = json.dumps({"model": model_id, "sig": sig}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class CompanyIndex:
    """Thread-safe, auto-refreshing hybrid index over company_data files."""

    def __init__(self, data_dir: Path, cache_path: Path | None = None) -> None:
        self.data_dir = data_dir
        self.cache_path = cache_path if cache_path is not None else (
            cfg.DENSE_CACHE_PATH if data_dir == cfg.COMPANY_DATA_DIR else None
        )
        self._lock = threading.Lock()
        self._signature: tuple[tuple[str, float, int], ...] = ()
        self._dense_signature: tuple[tuple[str, float, int], ...] = ()
        self._dense_loading_sig: tuple[tuple[str, float, int], ...] | None = None
        self.dense_status: str = "disabled"
        self.chunks: list[dict[str, str]] = []
        self.source_tokens: list[set[str]] = []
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
            if path.is_file() and path.suffix.lower() in cfg.INDEXABLE_SUFFIXES:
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
            cfg.logger.exception("Failed to load aliases.json")
        return {}

    def ensure_fresh(self, background_dense: bool = True) -> None:
        """Rebuild sparse/trigram index synchronously if files changed; warm dense embeddings safely."""
        sig = self._scan_signature()
        should_warm_dense = False
        dense_texts: list[str] = []

        with self._lock:
            if sig != self._signature:
                self._rebuild(sig)

            dense_enabled = cfg.env_bool("ENABLE_DENSE_EMBEDDINGS", cfg.ENABLE_DENSE_EMBEDDINGS)
            if not dense_enabled:
                self.dense_status = "disabled"
            elif self.chunks and self._dense_signature != sig and self._dense_loading_sig != sig:
                self.dense_status = "loading"
                self._dense_loading_sig = sig
                dense_texts = [f"{c['source']}: {c['text']}" for c in self.chunks]
                should_warm_dense = True

        if should_warm_dense:
            if background_dense:
                threading.Thread(
                    target=self._populate_dense_vectors,
                    args=(sig, dense_texts),
                    daemon=True,
                ).start()
            else:
                self._populate_dense_vectors(sig, dense_texts)

    def _try_load_cached_dense(self, cache_key: str, expected_len: int) -> Any | None:
        if np is None or self.cache_path is None or not self.cache_path.exists():
            return None
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                stored_key = str(data["key"].item()) if "key" in data else ""
                if stored_key == cache_key and "vecs" in data:
                    vecs = np.asarray(data["vecs"], dtype="float32")
                    if len(vecs) == expected_len:
                        return vecs
        except Exception:
            cfg.logger.warning("Ignoring corrupt dense cache at %s", self.cache_path)
        return None

    def _save_cached_dense(self, cache_key: str, vecs: Any) -> None:
        if np is None or self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_suffix(".tmp.npz")
            np.savez(tmp_path, key=np.array(cache_key), vecs=np.asarray(vecs, dtype="float32"))
            os.replace(tmp_path, self.cache_path)
        except Exception:
            cfg.logger.warning("Could not write dense embedding cache to %s", self.cache_path)

    def _populate_dense_vectors(
        self,
        expected_sig: tuple[tuple[str, float, int], ...],
        texts: list[str],
    ) -> None:
        model_id = os.environ.get("EMBEDDING_MODEL", cfg.EMBEDDING_MODEL)
        model = get_dense_model(model_id)
        if model is None:
            with self._lock:
                if self._dense_loading_sig == expected_sig:
                    self._dense_loading_sig = None
                    self.dense_status = "unavailable"
            return

        cache_key = _dense_cache_key(model_id, expected_sig)
        vecs = self._try_load_cached_dense(cache_key, len(texts))
        from_cache = vecs is not None
        if vecs is None:
            try:
                embs = model.encode(texts, normalize_embeddings=True)
                vecs = np.asarray(embs, dtype="float32") if np is not None else [e.tolist() for e in embs]
                self._save_cached_dense(cache_key, vecs)
            except Exception:
                cfg.logger.exception("Failed computing dense embeddings")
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
                cfg.logger.info(
                    "Dense embeddings ready (model=%s, chunks=%d, cached=%s)",
                    model_id,
                    len(texts),
                    from_cache,
                )
            if self._dense_loading_sig == expected_sig:
                self._dense_loading_sig = None

    def _rebuild(self, sig: tuple[tuple[str, float, int], ...]) -> None:
        new_chunks: list[dict[str, str]] = []
        file_count = 0
        self.aliases = self._load_aliases()

        for path_str, _, _ in sig:
            path = Path(path_str)
            if path.name.lower() in cfg.CONFIG_DATA_FILES:
                continue
            rel = str(path.relative_to(self.data_dir))
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                cfg.logger.warning("Could not read data file: %s", rel)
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
        src_toks: list[set[str]] = []
        raw_ngrams: list[Counter[str]] = []
        ng_df: Counter[str] = Counter()

        for ch in new_chunks:
            combined = f"{ch['source']} {ch['text']}"
            toks = cfg.tokenize(combined)
            tf = Counter(toks)
            tfs.append(tf)
            lens.append(len(toks))
            src_toks.append(set(cfg.tokenize(ch["source"])) - cfg.BRAND_FILENAME_TOKENS)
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
        self.source_tokens = src_toks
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
        effective_top_k = top_k if top_k is not None else cfg.TOP_K

        with self._lock:
            if not self.chunks:
                return []

            q_tokens_raw = cfg.tokenize(query)
            build_intent = cfg.has_any_word(
                query,
                ("build", "develop", "create", "make", "want", "need", "how to", "how do we", "process", "quote", "quotation"),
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
                src_toks = self.source_tokens[idx] if idx < len(self.source_tokens) else set()
                for term in q_tokens:
                    if term in src_toks:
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
                if hybrid >= cfg.MIN_SCORE:
                    scored.append((hybrid, idx))

            scored.sort(key=lambda x: x[0], reverse=True)
            if not scored:
                return []

            out: list[dict[str, str]] = []
            total_chars = 0
            per_source: Counter[str] = Counter()
            for _, idx in scored:
                ch = self.chunks[idx]
                if per_source[ch["source"]] >= cfg.MAX_CHUNKS_PER_SOURCE:
                    continue
                if total_chars + len(ch["text"]) > cfg.MAX_CONTEXT_CHARS and out:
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
                    cfg.logger.exception("Failed to load facts.json")
                self._sig = sig
            return self._facts


INDEX = CompanyIndex(cfg.COMPANY_DATA_DIR)
FACTS = FactsStore(cfg.COMPANY_DATA_DIR)
