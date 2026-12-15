"""
Lightweight local RAG backend for Company Data + llama.cpp (Qwen3-1.7B).
Uses only Python standard library. Automatically indexes ../company_data
(.txt, .json, .md, .csv) and proxies streaming /v1/chat/completions to
llama-server at http://localhost:8080.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
COMPANY_DATA_DIR = (
    BASE_DIR / "ChatUI" / "company_data"
    if (BASE_DIR / "ChatUI" / "company_data").exists()
    and any((BASE_DIR / "ChatUI" / "company_data").iterdir())
    else BASE_DIR / "company_data"
)
LLAMA_CHAT_URL = os.environ.get("LLAMA_CHAT_URL", "http://127.0.0.1:8080/v1/chat/completions")
HOST = os.environ.get("RAG_HOST", "127.0.0.1")
PORT = int(os.environ.get("RAG_PORT", "8001"))

CHUNK_MAX_CHARS = 1200
CHUNK_OVERLAP_CHARS = 100
TOP_K = 2
MAX_CONTEXT_CHARS = 1400
MAX_HISTORY_MESSAGES = 4

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "which", "who", "why",
    "how", "this", "these", "those", "you", "your", "i", "me", "my", "we",
    "our", "they", "their", "or", "if", "can", "do", "does", "did", "hai",
    "ka", "ki", "ke", "ko", "me", "se", "aur", "kya", "ye", "wo", "hain",
    "de", "do", "dena", "bata", "batao", "apna", "apni", "apne", "mujhe", "mereko",
}

SYNONYMS = {
    "location": ["contact", "details", "offices", "addresses", "locations", "branch", "ahmedabad", "bhuj"],
    "address": ["contact", "details", "offices", "addresses", "locations", "branch"],
    "office": ["contact", "details", "offices", "addresses", "locations", "branch"],
    "branch": ["contact", "details", "offices", "addresses", "locations", "ahmedabad", "bhuj", "usa", "south", "africa"],
    "branches": ["contact", "details", "offices", "addresses", "locations", "ahmedabad", "bhuj", "usa", "south", "africa"],
    "start": ["company", "history", "2010", "2011", "founded", "began"],
    "started": ["company", "history", "2010", "2011", "founded", "began"],
    "when": ["company", "history", "2010", "2011", "founded", "began"],
    "where": ["contact", "details", "offices", "addresses", "locations"],
    "kahan": ["contact", "details", "offices", "addresses", "locations"],
    "kidhar": ["contact", "details", "offices", "addresses", "locations"],
    "join": ["job", "hr", "career", "hiring", "contact"],
    "career": ["job", "hr", "contact"],
    "hiring": ["job", "hr", "contact"],
    "apply": ["job", "hr", "contact"],
    "service": ["website", "mobile", "app", "development", "portfolio", "solutions"],
    "provide": ["website", "mobile", "app", "development", "solutions"],
    "providing": ["website", "mobile", "app", "development", "solutions"],
    "owner": ["ceo", "founder", "leadership", "vishal", "shah"],
    "boss": ["ceo", "founder", "leadership", "vishal", "shah"],
    "founder": ["ceo", "leadership", "vishal"],
    "price": ["quotation", "payment", "terms"],
    "cost": ["quotation", "payment", "terms"],
    "email": ["contact", "details", "info"],
    "phone": ["contact", "details", "number"],
    "number": ["contact", "details", "phone"],
    "social": ["social", "media", "links"],
    "instagram": ["social", "media", "links"],
    "linkedin": ["social", "media", "links"],
    "facebook": ["social", "media", "links"],
    "meaning": ["opti", "matrix", "mean"],
    "history": ["company", "history", "started"],
    "website": ["official", "website", "optimatrix", "url"],
    "site": ["official", "website", "optimatrix", "url"],
    "head": ["head", "office", "ahmedabad"],
}

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def stem_word(w: str) -> str:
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
    return [
        stem_word(t)
        for t in TOKEN_RE.findall(text.lower())
        if t not in STOPWORDS and len(t) > 1
    ]


def chunk_text(text: str, source: str) -> list[dict[str, str]]:
    text = text.replace("\r\n", "\n").strip()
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
            start = 0
            while start < len(para):
                end = min(start + CHUNK_MAX_CHARS, len(para))
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(0, end - CHUNK_OVERLAP_CHARS)
        elif not current:
            current = para
        elif len(current) + 2 + len(para) <= CHUNK_MAX_CHARS:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            tail = current[-CHUNK_OVERLAP_CHARS:] if len(current) > CHUNK_OVERLAP_CHARS else ""
            current = f"{tail}\n\n{para}".strip() if tail else para

    if current:
        chunks.append(current)

    return [{"source": source, "text": c} for c in chunks]


def format_json_records(data: Any, prefix: str = "") -> list[str]:
    """Convert arbitrary JSON into readable text blocks for chunking."""
    if isinstance(data, list):
        blocks: list[str] = []
        for idx, item in enumerate(data, 1):
            if isinstance(item, (dict, list)):
                lines = flatten_json(item, prefix=f"Item {idx}")
                blocks.append("\n".join(lines))
            else:
                blocks.append(f"{prefix} {idx}: {item}".strip())
        return blocks
    if isinstance(data, dict):
        # If top-level dict has large list values, split per section
        blocks = []
        for key, val in data.items():
            if isinstance(val, list):
                blocks.append(f"## {key}")
                blocks.extend(format_json_records(val, prefix=str(key)))
            elif isinstance(val, dict):
                lines = flatten_json(val, prefix=str(key))
                blocks.append("\n".join(lines))
            else:
                blocks.append(f"{key}: {val}")
        return blocks
    return [str(data)]


def flatten_json(obj: Any, prefix: str = "") -> list[str]:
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


class CompanyIndex:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._signature: tuple[tuple[str, float, int], ...] = ()
        self.chunks: list[dict[str, str]] = []
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 1.0
        self.file_count: int = 0

    def _scan_signature(self) -> tuple[tuple[str, float, int], ...]:
        if not self.data_dir.exists():
            return ()
        items: list[tuple[str, float, int]] = []
        for path in sorted(self.data_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".json", ".md", ".csv"}:
                stat = path.stat()
                items.append((str(path), stat.st_mtime, stat.st_size))
        return tuple(items)

    def ensure_fresh(self) -> None:
        sig = self._scan_signature()
        with self._lock:
            if sig == self._signature:
                return
            self._rebuild(sig)

    def _rebuild(self, sig: tuple[tuple[str, float, int], ...]) -> None:
        new_chunks: list[dict[str, str]] = []
        file_count = 0

        for path_str, _, _ in sig:
            path = Path(path_str)
            rel = str(path.relative_to(self.data_dir))
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            file_count += 1
            if path.suffix.lower() == ".json":
                try:
                    parsed = json.loads(raw)
                    blocks = format_json_records(parsed)
                    text = "\n\n".join(blocks)
                except json.JSONDecodeError:
                    text = raw
                new_chunks.extend(chunk_text(text, rel))
            else:
                new_chunks.extend(chunk_text(raw, rel))

        tfs: list[Counter[str]] = []
        dfs: Counter[str] = Counter()
        lens: list[int] = []

        for ch in new_chunks:
            toks = tokenize(f"{ch['source']} {ch['text']}")
            tf = Counter(toks)
            tfs.append(tf)
            lens.append(len(toks))
            for term in tf:
                dfs[term] += 1

        self.chunks = new_chunks
        self.term_freqs = tfs
        self.doc_freqs = dfs
        self.doc_lens = lens
        self.avg_dl = (sum(lens) / len(lens)) if lens else 1.0
        self.file_count = file_count
        self._signature = sig

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, str]]:
        self.ensure_fresh()
        with self._lock:
            if not self.chunks:
                return []

            q_tokens_raw = tokenize(query)
            vocab = list(self.doc_freqs.keys())
            expanded: list[str] = []
            for tok in q_tokens_raw:
                expanded.append(tok)
                if tok not in self.doc_freqs and len(tok) >= 4:
                    expanded.extend(difflib.get_close_matches(tok, vocab, n=2, cutoff=0.75))
                if tok in SYNONYMS:
                    expanded.extend(SYNONYMS[tok])
            q_tokens = list(dict.fromkeys(expanded))

            q_lower = query.lower().strip()
            n_docs = len(self.chunks)
            k1 = 1.5
            b = 0.75

            scored: list[tuple[float, int]] = []
            for idx, tf in enumerate(self.term_freqs):
                dl = self.doc_lens[idx] or 1
                score = 0.0
                source_lower = self.chunks[idx]["source"].lower()
                if source_lower == "contact details.txt" and any(t in q_tokens for t in ("branch", "office", "location", "address", "contact", "phone", "email", "number")):
                    score += 12.0
                for term in q_tokens:
                    if term in source_lower:
                        score += 2.0
                    f = tf.get(term, 0)
                    if f == 0:
                        continue
                    df = self.doc_freqs.get(term, 0)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    denom = f + k1 * (1.0 - b + b * (dl / self.avg_dl))
                    score += idf * (f * (k1 + 1.0)) / denom

                if q_lower and q_lower in self.chunks[idx]["text"].lower():
                    score += 3.0

                if score > 0.0:
                    scored.append((score, idx))

            scored.sort(key=lambda x: x[0], reverse=True)
            candidates = scored if scored else [(0.0, i) for i in range(min(2, len(self.chunks)))]

            out: list[dict[str, str]] = []
            total_chars = 0
            per_source: Counter[str] = Counter()
            for _, idx in candidates:
                ch = self.chunks[idx]
                if per_source[ch["source"]] >= 1:
                    continue
                if total_chars + len(ch["text"]) > MAX_CONTEXT_CHARS and out:
                    continue
                out.append(ch)
                per_source[ch["source"]] += 1
                total_chars += len(ch["text"])
                if len(out) >= top_k:
                    break
            return out


INDEX = CompanyIndex(COMPANY_DATA_DIR)
SESSION_LOCK = threading.Lock()
SESSION_MEMORY: dict[str, dict[str, Any]] = {}
CACHE_LOCK = threading.Lock()
RESPONSE_CACHE: dict[tuple[Any, ...], str] = {}


def update_session_memory(chat_id: str | None, messages: list[dict[str, Any]], sessions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    with SESSION_LOCK:
        if isinstance(sessions, list):
            for idx, s in enumerate(sessions):
                sid = str(s.get("id") or f"session-{idx + 1}")
                SESSION_MEMORY[sid] = {
                    "id": sid,
                    "title": str(s.get("title") or "Untitled"),
                    "updated": int(s.get("updated") or 0),
                    "messages": [
                        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                        for m in (s.get("messages") or [])
                        if m.get("role") in {"user", "assistant"}
                    ],
                }
        if chat_id and messages:
            existing = SESSION_MEMORY.get(chat_id, {})
            first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "New chat")
            SESSION_MEMORY[chat_id] = {
                "id": chat_id,
                "title": existing.get("title") or first_user[:40],
                "updated": existing.get("updated") or int(time.time() * 1000),
                "messages": [
                    {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    for m in messages
                    if m.get("role") in {"user", "assistant"}
                ],
            }
        ordered = sorted(SESSION_MEMORY.values(), key=lambda x: x.get("updated", 0))
        return ordered


def _extract_ordinal(q: str) -> tuple[int, bool] | None:
    """Return (n, from_end). E.g. '2nd' -> (2, False), 'last 2nd' -> (2, True), 'last' -> (1, True)."""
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
    user_query = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_query = str(m.get("content", "")).lower().strip()
            break

    if not user_query:
        return None

    asks_memory = any(
        w in user_query
        for w in (
            "chat history", "all chats", "my chats", "previous chat", "last chat",
            "1st chat", "2nd chat", "3rd chat", "4th chat", "5th chat",
            "first chat", "second chat", "third chat", "pehla chat", "dusra chat", "doosra chat",
            "1st message", "2nd message", "3rd message", "first message", "second message",
            "1st question", "2nd question", "first question", "second question",
            "kya pucha", "kya baat hui", "kya tha",
        )
    )
    if not asks_memory:
        return None

    # Exclude the current memory-question itself from user messages
    prior_user_msgs = [
        str(m.get("content", ""))
        for m in messages[:-1]
        if m.get("role") == "user"
    ]

    if any(w in user_query for w in ("chat history", "all chats", "my chats")):
        if not ordered_sessions:
            return "📝 No chat sessions are recorded in memory yet."
        lines = [f"🗂️ Here is your **Chat History** ({len(ordered_sessions)} sessions):\n"]
        for i, s in enumerate(ordered_sessions, 1):
            u_count = sum(1 for m in s["messages"] if m["role"] == "user")
            lines.append(f"{i}. **{s['title']}** ({u_count} user messages)")
        return "\n".join(lines)

    parsed = _extract_ordinal(user_query)
    if parsed is None:
        return None
    ordinal, from_end = parsed

    asks_message_only = any(w in user_query for w in ("message", "question", "sawaal", "pucha"))
    if asks_message_only or len(ordered_sessions) <= 1:
        if not prior_user_msgs:
            return "📝 There are no earlier messages in this chat session yet."
        idx = (len(prior_user_msgs) - ordinal) if from_end else (ordinal - 1)
        if idx < 0 or idx >= len(prior_user_msgs):
            return f"📝 You have **{len(prior_user_msgs)}** earlier message(s) in this chat, so that message was not found."
        label = f"last #{ordinal}" if from_end else f"#{idx + 1}"
        return f"💬 Your {label} message in this chat (#{idx + 1}) was:\n\n> {prior_user_msgs[idx]}"

    # Session-wise recall
    if from_end:
        # 'last' (1) means the previous session before current (if current is last), or last Nth
        s_idx = len(ordered_sessions) - ordinal - (1 if ordered_sessions[-1].get("id") == chat_id else 0)
    else:
        s_idx = ordinal - 1
    if s_idx < 0 or s_idx >= len(ordered_sessions):
        return f"🗂️ You currently have **{len(ordered_sessions)}** chat session(s), so that session was not found."

    sess = ordered_sessions[s_idx]
    lines = [f"🗂️ **Chat Session #{s_idx + 1}:** *{sess['title']}*\n"]
    for m in sess["messages"][:6]:
        who = "🧑 **You:**" if m["role"] == "user" else "🤖 **Opti Matrix AI:**"
        snippet = m["content"].replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220] + "…"
        lines.append(f"- {who} {snippet}")
    if len(sess["messages"]) > 6:
        lines.append(f"\n*(+{len(sess['messages']) - 6} more messages in this session)*")
    return "\n".join(lines)


HINGLISH_REPLACEMENTS = [
    (r"\b(tu|tum|aap)\s+(kon|kaun)\s+(hai|ho)\b", "who are you"),
    (r"\b(kon|kaun)\s+(hai|ho)\b", "who is"),
    (r"\b(kahan|kaha|kidhar)\b", "where location address office"),
    (r"\b(banvani|banwani|banana|banwana)\b", "develop build"),
    (r"\b(de|do|dena|bata|batao|dikhao|dikha)\b", "show"),
    (r"\b(apna|apni|apne|tumhara|tumhari|aapka|aapki)\b", "your company"),
    (r"\b(kab)\b", "when started founded"),
    (r"\b(unhone|inhone)\b", "they"),
    (r"\b(koi)\b", "any"),
    (r"\b(kitne|kitna)\b", "how many"),
    (r"\b(sare|saare|sabhi|sab)\b", "all"),
    (r"\b(paisa|kharcha|charge|fees)\b", "payment pricing cost"),
    (r"\b(kaise)\b", "how"),
]


def normalize_hinglish(text: str) -> str:
    out = text.strip()
    for pattern, repl in HINGLISH_REPLACEMENTS:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def try_fast_project_response(messages: list[dict[str, Any]]) -> str | None:
    """Return an instant, complete Markdown list of all or filtered projects with links."""
    user_query = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_query = normalize_hinglish(str(m.get("content", ""))).lower().strip()
            break

    if not user_query:
        return None

    web_file = COMPANY_DATA_DIR / "Website Projects.json"
    app_file = COMPANY_DATA_DIR / "App Projects.json"
    if not web_file.exists() and not app_file.exists():
        return None

    tech_filters = {
        "php": "PHP",
        "wordpress": "WordPress",
        "html5": "HTML5",
        "html": "HTML5",
        "vue.js": "Vue.js",
        "vuejs": "Vue.js",
        "vue": "Vue.js",
    }
    cat_filters = {
        "ecommerce": "eCommerce Website",
        "e-commerce": "eCommerce Website",
        "corporate": "Corporate Website",
        "travel": "Travel and Tourism",
        "tourism": "Travel and Tourism",
        "education": "Education",
        "healthcare": "Healthcare",
        "medical": "Healthcare",
        "real estate": "Real Estate",
        "realestate": "Real Estate",
        "property": "Real Estate",
        "manufacturer": "Manufacturer Industrial",
        "industrial": "Manufacturer Industrial",
        "cargo": "Cargo And Courier Services",
        "courier": "Cargo And Courier Services",
        "religious": "Religious",
        "community": "Religious and Communities",
    }

    matched_tech = next((v for k, v in tech_filters.items() if re.search(rf"\b{re.escape(k)}\b", user_query)), None)
    matched_cat = next((v for k, v in cat_filters.items() if k in user_query), None)

    # Do not hijack location/contact/process/hiring questions as project lists
    if any(w in user_query for w in ("where", "location", "address", "office", "contact", "develop", "build", "price", "cost", "payment", "how ")):
        return None

    asks_projects = any(
        w in user_query
        for w in ("project", "projects", "portfolio", "eportfolio", "website", "websites", "app", "apps")
    )
    asks_app_only = any(w in user_query for w in ("mobile app", "mobile application", "app project", "apps")) and "web" not in user_query
    asks_list = any(
        w in user_query
        for w in (
            "all", "list", "show", "send", "what ", "built", "developed",
            "how many", "display", "link", "links", "portfolio", "eportfolio",
        )
    )

    if not (asks_projects and (asks_list or matched_tech or matched_cat)):
        return None

    def format_web_item(idx: int, p: dict[str, Any]) -> str:
        name = str(p.get("project_name") or "Untitled").strip()
        site = str(p.get("project_site") or "").strip()
        cat = str(p.get("project_category") or "").strip()
        lang = str(p.get("programming_language") or "").strip()
        meta = " · ".join(x for x in (cat, lang) if x)
        title = f"[{name}]({site})" if site.startswith(("http://", "https://")) else f"**{name}**"
        return f"{idx}. {title}" + (f" — *{meta}*" if meta else "")

    parts: list[str] = []

    if matched_tech or matched_cat:
        filter_label = " + ".join(x for x in (matched_tech, matched_cat) if x)
        if web_file.exists():
            web_projects = json.loads(web_file.read_text(encoding="utf-8", errors="replace"))
            filtered = [
                p for p in web_projects
                if (not matched_tech or str(p.get("programming_language", "")).lower() == matched_tech.lower())
                and (not matched_cat or matched_cat.lower() in str(p.get("project_category", "")).lower())
            ]
            if filtered:
                parts.append(f"Here are the **{filter_label}** projects by **Opti Matrix Solutions** ({len(filtered)} found) 🚀✨\n")
                parts.append(f"### 🌐 Matching Website Projects ({len(filtered)})")
                for idx, p in enumerate(filtered, 1):
                    parts.append(format_web_item(idx, p))
                parts.append("\n🔗 **Full Portfolio:** [https://www.optimatrix.in/portfolio](https://www.optimatrix.in/portfolio)")
                return "\n".join(parts)
        return None

    if asks_app_only and app_file.exists():
        try:
            app_projects = json.loads(app_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(app_projects, list) and app_projects:
                parts.append(f"### 📱 Mobile App Projects ({len(app_projects)})")
                for idx, p in enumerate(app_projects, 1):
                    name = str(p.get("project_name") or "Untitled").strip()
                    cat = str(p.get("project_category") or "").strip()
                    parts.append(f"{idx}. **{name}**" + (f" — *{cat}*" if cat else ""))
                parts.append("\n🔗 **App Portfolio:** [https://www.optiinfo.com/app-portfolio](https://www.optiinfo.com/app-portfolio)")
                return "\n".join(parts)
        except Exception:
            pass

    parts.append("Here is the complete list of **Opti Matrix Solutions** projects 🚀✨\n")

    if web_file.exists():
        try:
            web_projects = json.loads(web_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(web_projects, list) and web_projects:
                parts.append(f"### 🌐 Website Projects ({len(web_projects)})")
                for idx, p in enumerate(web_projects, 1):
                    parts.append(format_web_item(idx, p))
                parts.append("")
        except Exception:
            pass

    if app_file.exists():
        try:
            app_projects = json.loads(app_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(app_projects, list) and app_projects:
                parts.append(f"### 📱 Mobile App Projects ({len(app_projects)})")
                for idx, p in enumerate(app_projects, 1):
                    name = str(p.get("project_name") or "Untitled").strip()
                    cat = str(p.get("project_category") or "").strip()
                    parts.append(f"{idx}. **{name}**" + (f" — *{cat}*" if cat else ""))
                parts.append("")
        except Exception:
            pass

    parts.append("🔗 **Full Portfolio:** [https://www.optimatrix.in/portfolio](https://www.optimatrix.in/portfolio)")
    return "\n".join(parts)


def try_fast_faq_response(messages: list[dict[str, Any]]) -> str | None:
    """Return instant, accurate structured answers for core company FAQs."""
    user_query = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_query = normalize_hinglish(str(m.get("content", ""))).lower().strip()
            break

    if not user_query:
        return None

    sections: list[str] = []

    # 1. Contact & Office Locations (with specific branch filtering)
    if any(w in user_query for w in ("location", "locations", "address", "addresses", "office", "offices", "branch", "contact", "phone", "number", "email", "hr", "join", "job", "ahmedabad", "bhuj", "usa", "south africa")):
        if any(w in user_query for w in ("head office", "ahmedabad", "main office")):
            sections.append(
                "🏢 **Opti Matrix Solutions — Head Office (Ahmedabad)** 📍\n\n"
                "- **Address:** 706, Indraprastha Corporate, Corporate Road, Opp. Shell Petrol Pump, Prahlad Nagar, Ahmedabad, Gujarat 380015\n"
                "- 📞 **Head Office Phone:** +91 81283 61116\n"
                "- 💼 **Sales Inquiries:** +91 75750 58824\n"
                "- 🤝 **HR / Job Inquiries:** +91 99792 61116\n"
                "- 📧 **Email:** info@optimatrix.in"
            )
        elif "bhuj" in user_query:
            sections.append(
                "🏢 **Opti Matrix Solutions — Bhuj Branch** 📍\n\n"
                "- **Address:** 207, Merry Rajaram Complex, Hospital Road, Vijay Nagar, Bhuj, Gujarat 370001\n"
                "- 📞 **Phone / Sales:** +91 75750 58824\n"
                "- 🤝 **HR / Job Inquiries:** +91 99792 61116\n"
                "- 📧 **Email:** info@optimatrix.in"
            )
        elif any(w in user_query for w in ("usa", "united states", "jersey")):
            sections.append(
                "🏢 **Opti Matrix Solutions — USA Office** 📍\n\n"
                "- **Address:** 79 Columbia Ave, Apt 3, Jersey City, NJ 07307, United States\n"
                "- 📞 **USA Phone:** +1 516 499 3880\n"
                "- 📧 **Email:** info@optimatrix.in"
            )
        elif any(w in user_query for w in ("south africa", "pretoria")):
            sections.append(
                "🏢 **Opti Matrix Solutions — South Africa Office** 📍\n\n"
                "- **Address:** 325 Esseln Street, Pretoria 0002, South Africa\n"
                "- 📞 **South Africa Phone:** +27 12 34 33 515\n"
                "- 📧 **Email:** info@optimatrix.in"
            )
        else:
            sections.append(
                "Here are the official **Opti Matrix Solutions** office locations & contact details 📍📞\n\n"
                "- 📧 **Email:** info@optimatrix.in\n"
                "- 💼 **Sales Inquiries:** +91 75750 58824\n"
                "- 🤝 **HR / Job Inquiries:** +91 99792 61116\n\n"
                "### 🏢 Branch Locations\n"
                "1. **Head Office (Ahmedabad, India):** 706, Indraprastha Corporate, Corporate Road, Opp. Shell Petrol Pump, Prahlad Nagar, Ahmedabad, Gujarat 380015 — 📞 +91 81283 61116\n"
                "2. **Bhuj Branch (India):** 207, Merry Rajaram Complex, Hospital Road, Vijay Nagar, Bhuj, Gujarat 370001 — 📞 +91 75750 58824\n"
                "3. **USA Office:** 79 Columbia Ave, Apt 3, Jersey City, NJ 07307, United States — 📞 +1 516 499 3880\n"
                "4. **South Africa Office:** 325 Esseln Street, Pretoria 0002, South Africa — 📞 +27 12 34 33 515"
            )

    # 2. Leadership / CEO / Founder
    if any(w in user_query for w in ("ceo", "founder", "owner", "boss", "leadership", "vishal")):
        sections.append(
            "👨‍💼 **Vishal Shah** is the **Founder & CEO** of **Opti Matrix Solutions** 🚀\n\n"
            "- 🎓 Computer Science graduate with strong IT experience since **2007**\n"
            "- 🌍 Led Opti Matrix to deliver **500+ successful projects** globally\n"
            "- 🔗 **LinkedIn:** [View LinkedIn Profile](https://in.linkedin.com/in/shahvishal4u)"
        )

    # 3. Payment Terms
    if any(w in user_query for w in ("payment", "upfront", "advance", "milestone", "pricing", "cost")):
        sections.append(
            "💳 **Opti Matrix Solutions — Payment Terms** ✅\n\n"
            "- No, you do **not** have to pay 100% upfront.\n"
            "- We follow a transparent **milestone-based payment structure**: an initial deposit to kick off the project, followed by scheduled payments tied to deliverable phases (design approval, beta release, final launch).\n"
            "- 📋 All development costs are clearly outlined in your proposal. Third-party expenses (domain, hosting, external APIs) are discussed upfront and typically managed directly by the client."
        )

    # 4. Social Media Links
    if any(w in user_query for w in ("social", "instagram", "facebook", "linkedin", "twitter", "youtube", "pinterest")):
        sections.append(
            "🌐 Follow **Opti Matrix Solutions** on social media ✨\n\n"
            "- 📸 **Instagram:** [https://www.instagram.com/optiinfo](https://www.instagram.com/optiinfo) (`@optiinfo`)\n"
            "- 📘 **Facebook:** [https://www.facebook.com/OptiMatrix](https://www.facebook.com/OptiMatrix)\n"
            "- 🐦 **Twitter / X:** [https://twitter.com/optiinfo](https://twitter.com/optiinfo) (`@optiinfo`)\n"
            "- 💼 **LinkedIn:** [https://www.linkedin.com/company/opti-matrix](https://www.linkedin.com/company/opti-matrix)\n"
            "- ▶️ **YouTube:** [https://www.youtube.com/@OptiMatrix](https://www.youtube.com/@OptiMatrix)\n"
            "- 📌 **Pinterest:** [https://www.pinterest.com/optiinfo](https://www.pinterest.com/optiinfo)"
        )

    return "\n\n".join(sections) if sections else None


def build_rag_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    user_msgs = [
        normalize_hinglish(str(m.get("content", "")))
        for m in messages
        if m.get("role") == "user"
    ]
    current_query = user_msgs[-1] if user_msgs else ""
    prev_query = user_msgs[-2] if len(user_msgs) >= 2 else ""
    has_topic = any(
        w in current_query.lower()
        for w in ("branch", "office", "location", "address", "owner", "ceo", "founder", "payment", "project", "website", "history", "contact", "email", "hr", "social")
    )
    is_followup = (not has_topic) and bool(
        re.search(r"\b(he|his|him|she|her|they|their|it|its|that|this|those|them|uska|uski|unke|iska|iski)\b", current_query.lower())
        or len(current_query.split()) <= 3
    )
    search_query = f"{prev_query} {current_query}".strip() if is_followup and prev_query else current_query

    hits = INDEX.search(search_query)
    if hits:
        context_blocks = "\n\n".join(
            f"[Source: {h['source']}]\n{h['text']}" for h in hits
        )
        system_prompt = (
            "You are the official AI Assistant of Opti Matrix Solutions (IT, Web & Mobile App Development). "
            "'You'/'your company' = Opti Matrix Solutions. "
            "Portfolio websites/apps are CLIENT PROJECTS, not services Opti Matrix operates. "
            "For call/meeting bookings, refer to Sales +91 75750 58824 or info@optimatrix.in. "
            "Only share hr@optiinfo.com or +91 99792 61116 when asked about HR, jobs, or careers; for general/business/CEO inquiries use info@optimatrix.in or +91 81283 61116, and only include contact info when asked. "
            "For travel/ticket bookings, clarify Opti Matrix is an IT company. "
            "Answer concisely in English using ONLY facts, emails, phones, URLs, and addresses in Company Data below, with 1-2 emojis. "
            "Never invent details or use '[Insert ...]' placeholders.\n\n"
            f"=== COMPANY DATA ===\n{context_blocks}\n=== END COMPANY DATA ==="
        )
    else:
        system_prompt = (
            "You are the official AI Assistant of Opti Matrix Solutions. "
            "Whenever the user asks who you are, introduce yourself as the AI Assistant of Opti Matrix Solutions."
        )

    trimmed_history = [
        {
            "role": str(m.get("role", "user")),
            "content": str(m.get("content", ""))[:450],
        }
        for m in messages[-MAX_HISTORY_MESSAGES:]
        if m.get("role") in {"user", "assistant"}
    ]
    return [{"role": "system", "content": system_prompt}, *trimmed_history]


class RagHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in ("/health", "/api/status"):
            INDEX.ensure_fresh()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "company_data_dir": str(COMPANY_DATA_DIR),
                    "files_indexed": INDEX.file_count,
                    "chunks_indexed": len(INDEX.chunks),
                    "llama_url": LLAMA_CHAT_URL,
                },
            )
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        messages = payload.get("messages", [])
        stream = bool(payload.get("stream", False))
        chat_id = payload.get("chat_id")
        sessions = payload.get("sessions")
        ordered_sessions = update_session_memory(chat_id, messages, sessions)

        fast_text = (
            try_fast_memory_response(messages, chat_id, ordered_sessions)
            or try_fast_project_response(messages)
        )
        if fast_text is not None:
            self._send_fast_response(fast_text, payload.get("model", "Qwen_Qwen3-1.7B-Q4_K_M.gguf"), stream)
            return

        user_msgs = [
            normalize_hinglish(str(m.get("content", ""))).lower().strip()
            for m in messages
            if m.get("role") == "user"
        ]
        cache_key = (
            INDEX._signature,
            user_msgs[-1] if user_msgs else "",
            user_msgs[-2] if len(user_msgs) >= 2 and len((user_msgs[-1] if user_msgs else "").split()) <= 8 else "",
        )
        with CACHE_LOCK:
            cached_text = RESPONSE_CACHE.get(cache_key)
        if cached_text is not None:
            self._send_fast_response(cached_text, payload.get("model", "Qwen_Qwen3-1.7B-Q4_K_M.gguf"), stream)
            return

        upstream_payload = {
            "model": payload.get("model", "Qwen_Qwen3-1.7B-Q4_K_M.gguf"),
            "messages": build_rag_messages(messages),
            "stream": stream,
            "temperature": payload.get("temperature", 0.2),
            "top_p": payload.get("top_p", 0.9),
            "repeat_penalty": payload.get("repeat_penalty", 1.1),
            "max_tokens": payload.get("max_tokens", 380),
            "chat_template_kwargs": payload.get(
                "chat_template_kwargs", {"enable_thinking": False}
            ),
        }

        req = urllib.request.Request(
            LLAMA_CHAT_URL,
            data=json.dumps(upstream_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                self.send_response(resp.status)
                self._send_cors_headers()
                content_type = resp.headers.get(
                    "Content-Type",
                    "text/event-stream" if stream else "application/json",
                )
                self.send_header("Content-Type", content_type)
                if stream:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    collected: list[str] = []
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        if line in (b"\n", b"\r\n"):
                            self.wfile.flush()
                        if line.startswith(b"data:"):
                            raw_p = line[5:].strip()
                            if raw_p and raw_p != b"[DONE]":
                                try:
                                    delta = json.loads(raw_p).get("choices", [{}])[0].get("delta", {}).get("content")
                                    if isinstance(delta, str):
                                        collected.append(delta)
                                except Exception:
                                    pass
                    full_reply = "".join(collected).strip()
                    if full_reply:
                        with CACHE_LOCK:
                            if len(RESPONSE_CACHE) > 200:
                                RESPONSE_CACHE.clear()
                            RESPONSE_CACHE[cache_key] = full_reply
                else:
                    body = resp.read()
                    try:
                        full_reply = json.loads(body.decode("utf-8")).get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                        if full_reply:
                            with CACHE_LOCK:
                                if len(RESPONSE_CACHE) > 200:
                                    RESPONSE_CACHE.clear()
                                RESPONSE_CACHE[cache_key] = full_reply
                    except Exception:
                        pass
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self._send_json(exc.code, {"error": err_body})
        except Exception as exc:
            self._send_json(502, {"error": f"Upstream llama-server error: {exc}"})

    def _send_fast_response(self, text: str, model_name: str, stream: bool) -> None:
        if stream:
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk_size = 180
            for i in range(0, len(text), chunk_size):
                piece = text[i : i + chunk_size]
                sse = {
                    "id": "chatcmpl-fast",
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(sse)}\n\n".encode("utf-8"))
                self.wfile.flush()
            done_sse = {
                "id": "chatcmpl-fast",
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(f"data: {json.dumps(done_sse)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()
        else:
            self._send_json(
                200,
                {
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

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[RAG] {self.address_string()} - {format % args}", flush=True)


if __name__ == "__main__":
    COMPANY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX.ensure_fresh()
    print(
        f"Company RAG backend listening on http://{HOST}:{PORT} "
        f"(files={INDEX.file_count}, chunks={len(INDEX.chunks)})",
        flush=True,
    )
    server = ThreadingHTTPServer((HOST, PORT), RagHandler)
    server.serve_forever()
