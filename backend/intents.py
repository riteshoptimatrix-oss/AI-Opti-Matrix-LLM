"""
Session memory, domain fast-paths, identity/smalltalk/safety guardrails, and RAG prompt planning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

import config as cfg
import memory_db
import rag


SESSION_LOCK = threading.Lock()
SESSION_MEMORY: dict[str, dict[str, dict[str, Any]]] = {}
_DB_INITIALIZED = False


def load_persisted_memory() -> None:
    """Initialize SQLite DB, purge expired rows, and load persisted sessions into memory."""
    global _DB_INITIALIZED
    memory_db.init_db(cfg.MEMORY_DB_PATH)
    loaded = memory_db.load_all_sessions(cfg.MEMORY_DB_PATH)
    with SESSION_LOCK:
        SESSION_MEMORY.clear()
        SESSION_MEMORY.update(loaded)
        _DB_INITIALIZED = True


def clear_client_memory(client_key_hash: str) -> int:
    """Remove all stored chats and messages for a client from RAM and SQLite."""
    with SESSION_LOCK:
        SESSION_MEMORY.pop(client_key_hash, None)
    return memory_db.delete_client_memory(client_key_hash, cfg.MEMORY_DB_PATH)


def delete_chat_from_memory(client_key_hash: str, chat_id: str) -> int:
    """Remove a single chat for a client from RAM and SQLite."""
    with SESSION_LOCK:
        ns_store = SESSION_MEMORY.get(client_key_hash)
        if ns_store is not None:
            ns_store.pop(chat_id, None)
    return memory_db.delete_chat_memory(client_key_hash, chat_id, cfg.MEMORY_DB_PATH)


def _sanitize_messages_list(raw_msgs: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_msgs, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, dict) or m.get("role") not in {"user", "assistant"}:
            continue
        item: dict[str, Any] = {
            "role": str(m.get("role", "user")),
            "content": str(m.get("content", "")),
        }
        msg_id = m.get("id") or m.get("message_id")
        if msg_id is not None and str(msg_id).strip():
            item["id"] = str(msg_id).strip()
        ts = m.get("timestamp") if m.get("timestamp") is not None else m.get("ts")
        if ts is not None:
            item["timestamp"] = ts
        cleaned.append(item)
    return cleaned[-cfg.MAX_MESSAGES_PER_SESSION :]


def _message_stable_key(msg: dict[str, Any]) -> str:
    msg_id = msg.get("id")
    if msg_id:
        return f"id:{msg_id}"
    role = str(msg.get("role", ""))
    ts = str(msg.get("timestamp", ""))
    content_hash = hashlib.sha256(str(msg.get("content", "")).encode("utf-8")).hexdigest()[:16]
    return f"h:{role}:{ts}:{content_hash}"


def _merge_messages(
    existing_msgs: list[dict[str, Any]],
    incoming_msgs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge incoming messages into existing without shrinking or losing fuller content."""
    if not existing_msgs:
        return list(incoming_msgs)[-cfg.MAX_MESSAGES_PER_SESSION :]
    if not incoming_msgs:
        return list(existing_msgs)[-cfg.MAX_MESSAGES_PER_SESSION :]

    merged = [dict(m) for m in existing_msgs]
    key_to_idx: dict[str, int] = {_message_stable_key(m): i for i, m in enumerate(merged)}

    for inc in incoming_msgs:
        key = _message_stable_key(inc)
        inc_content = str(inc.get("content", ""))
        inc_role = str(inc.get("role", ""))

        if key in key_to_idx:
            idx = key_to_idx[key]
            if len(inc_content) > len(str(merged[idx].get("content", ""))):
                merged[idx] = dict(inc)
            continue

        # Handle truncated payloads (e.g., 300-char background sync vs 400+/1200-char stored msg)
        # without duplicating or shrinking already-stored messages.
        if not inc.get("id") and inc_content:
            matched_idx: int | None = None
            for i in range(len(merged) - 1, -1, -1):
                if str(merged[i].get("role", "")) != inc_role:
                    continue
                ex_content = str(merged[i].get("content", ""))
                if ex_content == inc_content or ex_content.startswith(inc_content) or inc_content.startswith(ex_content):
                    matched_idx = i
                    break
            if matched_idx is not None:
                if len(inc_content) > len(str(merged[matched_idx].get("content", ""))):
                    merged[matched_idx] = dict(inc)
                    key_to_idx[_message_stable_key(merged[matched_idx])] = matched_idx
                continue

        key_to_idx[key] = len(merged)
        merged.append(dict(inc))

    return merged[-cfg.MAX_MESSAGES_PER_SESSION :]


def update_session_memory(
    client_id: str | None,
    chat_id: str | None,
    messages: list[dict[str, Any]],
    sessions: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Sync and merge per-client session history with LRU eviction at MAX_SESSIONS."""
    if not client_id:
        return []

    namespace = str(client_id)
    now_ms = int(time.time() * 1000)
    with SESSION_LOCK:
        ns_store = SESSION_MEMORY.setdefault(namespace, {})
        if isinstance(sessions, list):
            for idx, s in enumerate(sessions):
                if not isinstance(s, dict):
                    continue
                sid = str(s.get("id") or f"session-{idx + 1}")
                existing = ns_store.get(sid, {})
                existing_msgs = existing.get("messages", [])
                incoming_msgs = _sanitize_messages_list(s.get("messages"))
                raw_updated = s.get("updated")
                incoming_updated = int(raw_updated) if raw_updated is not None else now_ms
                ns_store[sid] = {
                    "id": sid,
                    "title": str(s.get("title") or existing.get("title") or "Untitled"),
                    "updated": max(int(existing.get("updated") or 0), incoming_updated),
                    "messages": _merge_messages(existing_msgs, incoming_msgs),
                }
        if chat_id and messages:
            cid = str(chat_id)
            existing = ns_store.get(cid, {})
            existing_msgs = existing.get("messages", [])
            incoming_msgs = _sanitize_messages_list(messages)
            merged_msgs = _merge_messages(existing_msgs, incoming_msgs)
            first_user = next(
                (str(m.get("content", "")) for m in merged_msgs if isinstance(m, dict) and m.get("role") == "user"),
                "New chat",
            )
            ns_store[cid] = {
                "id": cid,
                "title": existing.get("title") or first_user[:40],
                "updated": max(int(existing.get("updated") or 0), now_ms),
                "messages": merged_msgs,
            }
        if len(ns_store) > cfg.MAX_SESSIONS:
            by_lru = sorted(ns_store.items(), key=lambda kv: kv[1].get("updated", 0))
            for old_sid, _ in by_lru[: len(ns_store) - cfg.MAX_SESSIONS]:
                ns_store.pop(old_sid, None)
        ordered = sorted(ns_store.values(), key=lambda x: x.get("updated", 0))
        snapshot = {
            sid: {
                "id": s["id"],
                "title": s["title"],
                "updated": s["updated"],
                "messages": [dict(m) for m in s["messages"]],
            }
            for sid, s in ns_store.items()
        }

    if _DB_INITIALIZED or cfg.MEMORY_DB_PATH.exists():
        memory_db.save_client_sessions(namespace, snapshot, cfg.MEMORY_DB_PATH)
    return ordered


def _extract_user_name(
    messages: list[dict[str, Any]],
    ordered_sessions: list[dict[str, Any]] | None = None,
) -> str:
    """Extract user's introduced name from the current conversation only (no cross-chat leakage)."""
    del ordered_sessions
    non_names = {
        "looking", "interested", "here", "asking", "from", "not", "sure", "new",
        "good", "fine", "ok", "okay", "who", "what", "why", "how", "where", "when",
        "a", "an", "the", "owner", "ceo", "founder", "boss", "opti", "matrix",
        "optimatrix", "vishal", "bot", "ai", "assistant", "no", "yes", "yeah",
        "nope", "nah", "hi", "hello", "hey", "hii", "thanks", "thank", "nothing",
        "never", "skip", "later", "unknown", "services", "projects", "contact",
    }
    pattern = re.compile(
        r"\b(?:i\s*'?m|i\s+am|my\s+name\s+is|mera\s+naam)\s+([a-zA-Z]{2,20}(?:\s+[a-zA-Z]{2,20})?)",
        flags=re.IGNORECASE,
    )
    bare_name_re = re.compile(r"^\s*([a-zA-Z]{2,20}(?:\s+[a-zA-Z]{2,20})?)\s*[.!]*$")
    found = ""
    for idx, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        content = str(m.get("content", "")).strip()
        nm = pattern.search(content)
        if nm:
            words = [w for w in nm.group(1).strip().split() if w.lower() not in non_names]
            if words:
                found = " ".join(w.capitalize() for w in words[:2])
            continue

        if idx > 0 and messages[idx - 1].get("role") == "assistant":
            prev_assistant = str(messages[idx - 1].get("content", "")).lower()
            asked_intro = any(
                k in prev_assistant
                for k in ("introduce yourself", "your name", "know your name", "what is your name", "tell me your name")
            )
            if asked_intro:
                bm = bare_name_re.match(content)
                if bm:
                    words = [w for w in bm.group(1).strip().split() if w.lower() not in non_names]
                    if words and len(words) == len(bm.group(1).strip().split()):
                        found = " ".join(w.capitalize() for w in words[:2])
    return found


def _last_user_raw_and_norm(messages: list[dict[str, Any]]) -> tuple[str, str]:
    for m in reversed(messages):
        if m.get("role") == "user":
            raw = str(m.get("content", "")).strip()
            return raw, rag.normalize_hinglish(raw).lower().strip()
    return "", ""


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


_MSG_ORDINAL_RE = re.compile(
    r"\b(?:"
    r"(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last|previous|pehla|pehle|pahla|dusra|doosra|teesra|tisra|chautha|panchva|\d+(?:st|nd|rd|th)?)\s+(?:message|question|sawaal)"
    r"|(?:message|question)\s+(?:number\s+)?\d+"
    r")\b",
    re.IGNORECASE,
)

_PREV_CHAT_REF_RE = re.compile(
    r"\b(?:previous|last|earlier|other|pichla|pichle)\s+chat\b"
    r"|\b(?:1st|first|2nd|second|3rd|third|4th|fourth|5th|fifth|pehla|dusra|doosra)\s+chat\b"
    r"|\bchat\s+(?:history|session|#?\d+)\b"
    r"|\b(?:all\s+chats|my\s+chats)\b",
    re.IGNORECASE,
)


def try_fast_memory_response(
    messages: list[dict[str, Any]],
    chat_id: str | None,
    ordered_sessions: list[dict[str, Any]],
) -> str | None:
    """Build structured memory recall text for chat history or previous chat/message queries."""
    _, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    has_msg_ordinal = bool(_MSG_ORDINAL_RE.search(user_query))
    has_chat_ref = bool(_PREV_CHAT_REF_RE.search(user_query))
    if not (has_msg_ordinal or has_chat_ref):
        return None

    prior_user_msgs = [str(m.get("content", "")) for m in messages[:-1] if m.get("role") == "user"]
    sidebar_sessions = list(reversed(ordered_sessions))
    other_sessions = [s for s in sidebar_sessions if not chat_id or s.get("id") != chat_id]

    if cfg.has_any_word(user_query, ("chat history", "all chats", "my chats")):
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

    # Explicit previous/earlier/numbered chat reference: never read the active chat as "previous chat".
    if has_chat_ref:
        is_relative_prev = cfg.has_any_word(user_query, ("previous", "last", "earlier", "other", "pichla", "pichle"))
        if is_relative_prev:
            if not other_sessions:
                return "There is no previous chat session recorded yet."
            sess_idx = ordinal - 1 if (not has_msg_ordinal and ordinal >= 1) else 0
            if sess_idx < 0 or sess_idx >= len(other_sessions):
                return f"You have **{len(other_sessions)}** earlier chat session(s), so that session was not found."
            sess = other_sessions[sess_idx]
            display_num = sess_idx + 1
        else:
            if not sidebar_sessions:
                return "No chat sessions are recorded in memory yet."
            sess_idx = (len(sidebar_sessions) - ordinal) if from_end else (ordinal - 1)
            if sess_idx < 0 or sess_idx >= len(sidebar_sessions):
                return f"You currently have **{len(sidebar_sessions)}** chat session(s), so that session was not found."
            sess = sidebar_sessions[sess_idx]
            if chat_id and sess.get("id") == chat_id and other_sessions:
                sess = other_sessions[0]
            display_num = sess_idx + 1

        if has_msg_ordinal:
            sess_user_msgs = [str(m.get("content", "")) for m in sess.get("messages", []) if m.get("role") == "user"]
            if not sess_user_msgs:
                return f"No user messages were found in **{sess.get('title', 'Previous chat')}**."
            m_parsed = _extract_ordinal(_MSG_ORDINAL_RE.search(user_query).group(0).lower())  # type: ignore[union-attr]
            if m_parsed is None:
                m_idx = 0
            else:
                m_ord, m_from_end = m_parsed
                m_idx = (len(sess_user_msgs) - m_ord) if m_from_end else (m_ord - 1)
            if m_idx < 0 or m_idx >= len(sess_user_msgs):
                return f"That previous chat has **{len(sess_user_msgs)}** user message(s), so message #{m_idx + 1} was not found."
            return f"Your message #{m_idx + 1} in **{sess.get('title', 'the previous chat')}** was:\n\n> {sess_user_msgs[m_idx]}"

        lines = [f"**Chat Session #{display_num}:** *{sess['title']}*\n"]
        for m in sess.get("messages", []):
            who = "**You:**" if m["role"] == "user" else "**Opti Matrix AI:**"
            snippet = str(m.get("content", "")).replace("\n", " ").strip()
            if len(snippet) > 300:
                snippet = snippet[:300] + "..."
            lines.append(f"- {who} {snippet}")
        return "\n".join(lines)

    # Message ordinal within the active chat only (e.g., "what was my 1st message")
    if not prior_user_msgs:
        return "There are no earlier messages in this chat session yet."
    idx = (len(prior_user_msgs) - ordinal) if from_end else (ordinal - 1)
    if idx < 0 or idx >= len(prior_user_msgs):
        return f"You have **{len(prior_user_msgs)}** earlier message(s) in this chat, so that message was not found."
    label = f"last #{ordinal}" if from_end else f"#{idx + 1}"
    return f"Your {label} message in this chat (#{idx + 1}) was:\n\n> {prior_user_msgs[idx]}"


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
        cfg.logger.exception("Failed to parse %s", path.name)
        return []


def try_fast_project_response(messages: list[dict[str, Any]]) -> str | None:
    """Return a structured Markdown list of all or filtered portfolio projects."""
    _, user_query = _last_user_raw_and_norm(messages)
    if not user_query:
        return None

    web_file = rag.INDEX.data_dir / "Website Projects.json"
    app_file = rag.INDEX.data_dir / "App Projects.json"
    if not web_file.exists() and not app_file.exists():
        return None

    facts = rag.FACTS.get()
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
    has_explicit_portfolio = cfg.has_any_word(
        user_query, ("portfolio", "eportfolio", "list", "show", "display", "examples", "sample")
    )
    service_or_non_portfolio = (
        cfg.has_any_word(
            user_query,
            (
                "where", "location", "address", "office", "contact", "price", "cost", "payment",
                "official", "step", "steps", "process", "procedure", "guide", "crash", "crashing",
                "bug", "bugs", "error", "errors", "fix", "issue", "issues", "problem", "broken",
                "repair", "support", "blockchain", "ai", "ml", "react", "flutter", "shopify",
                "laravel", "python", "java", "node", "angular",
            ),
        )
        or (cfg.has_any_word(user_query, ("develop", "build")) and not (has_explicit_portfolio and (matched_techs or matched_cats)))
        or (cfg.has_any_word(user_query, ("how",)) and not is_how_many)
        or (
            cfg.has_any_word(user_query, ("do you", "can you"))
            and not cfg.has_any_word(user_query, ("all", "list", "show", "portfolio", "eportfolio", "link", "links"))
        )
    )
    if service_or_non_portfolio:
        return None

    asks_projects = cfg.has_any_word(
        user_query,
        ("project", "projects", "portfolio", "eportfolio", "websites", "app", "apps", "application", "applications"),
    ) or (
        cfg.has_any_word(user_query, ("website",))
        and cfg.has_any_word(user_query, ("built", "developed", "portfolio", "project", "projects", "all", "list", "clients"))
    )
    asks_app_only = cfg.has_any_word(
        user_query, ("mobile", "app", "apps", "application", "applications", "android", "ios")
    ) and not cfg.has_any_word(user_query, ("web", "website", "websites"))
    asks_list = cfg.has_any_word(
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
    if not cfg.has_any_word(
        user_query,
        ("social", "instagram", "insta", "facebook", "fb", "linkedin", "twitter", "youtube", "yt", "pinterest"),
    ):
        return None

    facts = rag.FACTS.get()
    social_links = facts.get("social_links", []) if facts else []
    if not social_links:
        return None

    company_name = facts.get("company_name", "Opti Matrix Solutions")
    asks_vishal = cfg.has_any_word(user_query, ("vishal", "shah", "ceo", "founder"))
    ceo = facts.get("ceo", {})

    matched_platforms = [
        s for s in social_links
        if cfg.has_any_word(user_query, platform_keywords.get(str(s.get("label", "")).lower(), ()))
    ]
    if matched_platforms and not cfg.has_any_word(user_query, ("social", "all", "profiles", "links")):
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

    facts = rag.FACTS.get()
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

    if cfg.has_any_word(user_query, ("hr",)) and cfg.has_any_word(user_query, ("name", "who", "naam")):
        return (
            f"The individual name of **{company_name}**'s HR representative is not listed in public records.\n\n"
            f"You can reach our HR team directly at:\n"
            f"- **HR Email:** {hr_email}\n"
            f"- **HR Phone:** {hr_phone}"
        )

    asks_team_size = cfg.has_any_word(user_query, ("employee", "employees", "team", "staff", "members", "headcount")) and not cfg.has_any_word(
        user_query, ("address", "addresses", "location", "locations", "contact", "phone", "number", "email")
    )
    if (not asks_team_size) and cfg.has_any_word(
        user_query,
        ("location", "locations", "address", "addresses", "office", "offices", "branch", "branches", "contact", "phone", "number", "email", "hr", "join", "job"),
    ):
        matched_office = next((o for o in offices if cfg.has_any_word(user_query, o.get("keywords", []))), None)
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
                    if cfg.has_any_word(user_query, (c,))
                ),
                None,
            )
            asks_branch_count = cfg.has_any_word(user_query, ("how many", "count", "total")) and cfg.has_any_word(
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
    if ceo and not asks_external_ceo and cfg.has_any_word(user_query, ("ceo", "founder", "owner", "boss", "leadership", "vishal")):
        sections.append(
            f"**{ceo.get('name')}** is the **{ceo.get('title')}** of **{company_name}**.\n\n"
            f"- Computer Science graduate with IT experience since **{ceo.get('experience_since')}**\n"
            f"- Led Opti Matrix to deliver **{ceo.get('projects_delivered')} successful projects** globally\n"
            f"- **LinkedIn:** [View LinkedIn Profile]({ceo.get('linkedin_url')})"
        )

    if cfg.has_any_word(user_query, ("price", "pricing", "cost", "quote", "quotation", "estimate", "budget", "charges", "fees", "rate", "rates")):
        quote_lines = [
            f"**{company_name} — Pricing & Custom Quote**\n",
            "- Project cost depends on your specific requirements, features, design complexity, and timeline.",
            f"- **Call Sales for Exact Quote:** {sales_phone}" if sales_phone else "",
            f"- **Head Office:** {head_phone}" if head_phone else "",
            f"- **Email:** {official_email}" if official_email else "",
        ]
        sections.append("\n".join(line for line in quote_lines if line))

    payment_terms = facts.get("payment_terms", [])
    if payment_terms and cfg.has_any_word(user_query, ("payment", "upfront", "advance", "milestone", "pricing", "cost")):
        bullets = "\n".join(f"- {line}" for line in payment_terms)
        sections.append(f"**{company_name} — Payment Terms**\n\n{bullets}")

    social_text = try_fast_social_response(messages)
    if social_text:
        sections.append(social_text)

    office_timings = facts.get("office_timings", "")
    if office_timings and cfg.has_any_word(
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

    facts = rag.FACTS.get()
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    official_email = facts.get("official_email", "info@optimatrix.in")
    head_phone = facts.get("head_office_phone", "+91 81283 61116")
    hr_email = facts.get("hr_email", "hr@optiinfo.com")
    hr_phone = facts.get("hr_phone", "+91 99792 61116")

    asks_holidays = cfg.has_any_word(user_query, ("holiday", "holidays", "weekend"))
    asks_salary = cfg.has_any_word(user_query, ("salary", "package", "stipend", "ctc"))
    asks_headcount = cfg.has_any_word(
        user_query,
        ("employee", "employees", "developer", "developers", "engineer", "engineers", "designer", "designers", "team", "staff", "members", "headcount", "people"),
    ) and cfg.has_any_word(user_query, ("how many", "count", "size", "number", "total"))
    asks_openings = cfg.has_any_word(
        user_query, ("opening", "openings", "vacancy", "vacancies", "position", "positions", "domain", "domains", "role", "roles")
    ) and cfg.has_any_word(user_query, ("intern", "internship", "internships", "job", "jobs", "hiring", "career", "careers"))
    asks_private = cfg.has_any_word(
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

    facts = rag.FACTS.get()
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
        asked_vishal = cfg.has_any_word(user_query, ("vishal", "shah", "ceo", "founder", "owner"))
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
        cfg.has_any_word(user_query, ("you", "u", "your", "ur", "tu", "tum", "aap"))
        and cfg.has_any_word(user_query, ("vishal", "shah", "ceo", "founder", "owner", "boss", "human", "person"))
        and not cfg.has_any_word(user_query, ("who", "how", "connect", "contact", "reach", "linkedin", "about", "know", "tell", "meet"))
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
        if cfg.has_any_word(user_query, ("opti", "matrix", "optimatrix", "company")) or not cfg.has_any_word(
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
        local_dt = datetime.now(timezone(timedelta(minutes=cfg.TIMEZONE_OFFSET_MINUTES)))
        time_str = local_dt.strftime("%I:%M %p").lstrip("0")
        h = local_dt.hour
        period = "morning" if 5 <= h < 12 else ("afternoon" if 12 <= h < 17 else ("evening" if 17 <= h < 21 else "night"))

        is_ack = bool(
            re.search(
                r"^\s*(?:(?:ohh?[\s,.]+)?(?:ok(?:ay)?)(?:[\s,.]+ok(?:ay)?)*|alright|got\s+it|achha|accha|theek\s+hai|thik\s+hai)[\s!.]*$",
                user_query,
            )
        )
        if is_ack:
            name_note = f" You are speaking with {user_name}." if user_name else ""
            return [
                {
                    "role": "system",
                    "content": (
                        f"You are Opti Matrix AI, the official AI Assistant of {company_name}.{name_note} "
                        "The user sent a brief acknowledgment ('ok' / 'got it'). "
                        "Do NOT greet them with 'Hello' or 'Hi' or restart the conversation. "
                        "Reply warmly in 1 short sentence (e.g., 'Great, let me know if you need anything else!') and stay ready to help."
                    ),
                },
                {"role": "user", "content": raw_last},
            ]

        is_smalltalk = bool(
            re.search(
                r"\b(?:is\s+it|it\s+is|abhi)\s+(?:morning|afternoon|evening|night|raat|subah|shaam)\b"
                r"|\b(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|current\s+time|time\s+kya\s+hua)\b"
                r"|^\s*(?:ok(?:ay)?[\s,]+)?(?:thank\s*you|thanks|thx|shukriya|dhanyawad|good\s+day|have\s+a\s+(?:good|great|nice)\s+day|bye|goodbye|see\s+you)\b"
                r"|^\s*(?:no|nope|nah|nothing|all\s+good)(?:[\s,]+(?:thanks|thank\s*you|(?:i|you)\s+don'?t\s+need(?:\s+(?:anything|to\s+(?:assist|help)(?:\s+me)?))?|not\s+now|all\s+good|nothing(?:\s+else)?))?[\s!.]*$"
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

    if _CODE_GEN_RE.search(user_query) and not cfg.has_any_word(
        user_query, ("opti", "matrix", "optimatrix", "project", "projects", "portfolio", "service", "services", "quotation", "hire")
    ):
        return _out_of_scope_messages(
            company_name,
            official_email,
            raw_last,
            f"Politely explain in 1-2 natural sentences that you assist specifically with {company_name}'s IT services, portfolio, offices, and inquiries and cannot write general code or creative content.",
        )

    has_service_intent = cfg.has_any_word(
        user_query,
        (
            "opti", "matrix", "optimatrix", "website", "app", "software", "develop", "build",
            "create", "integrate", "integration", "api", "service", "services", "project",
            "quote", "quotation", "hire", "custom",
        ),
    )
    if not has_service_intent and (
        re.search(r"^\s*(?:what\s+is\s+)?\d+\s*[*+\-/×÷]\s*\d+\s*\??\s*$", user_query)
        or cfg.has_any_word(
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
        if cfg.has_any_word(search_query, ("name", "who", "naam")):
            parts.append(f"HR Name: Individual HR name is not listed in public records; share HR Email ({hr_email}) & HR Phone ({hr_phone})")

    if cfg.has_any_word(search_query, ("ceo", "founder", "owner", "leadership", "vishal", "shah", "who", "started", "founded", "history")):
        ceo_line = f"Founder & CEO: {ceo.get('name', 'Vishal Shah')}"
        if ceo.get("linkedin_url"):
            ceo_line += f" (LinkedIn: {ceo['linkedin_url']})"
        parts.append(ceo_line)

    if cfg.has_any_word(search_query, ("office", "offices", "branch", "branches", "location", "locations", "address", "addresses", "contact", "phone", "number")):
        if offices:
            office_summary = "; ".join(f"{o.get('short_label')}: {o.get('address')} ({o.get('phone')})" for o in offices)
            parts.append(f"Offices: {office_summary}")
        if sales_phone:
            parts.append(f"Sales: {sales_phone}")
        if head_phone:
            parts.append(f"Head Office Phone: {head_phone}")

    if office_timings and cfg.has_any_word(search_query, ("timing", "timings", "hours", "open", "closed", "monday", "friday", "saturday", "sunday", "working", "contact", "office")):
        parts.append(f"Timings: {office_timings}")

    if cfg.has_any_word(search_query, ("payment", "upfront", "advance", "milestone", "pricing", "cost", "terms")):
        parts.append("Payment Terms: No 100% upfront; milestone-based payments (initial deposit + phase deliverables)")

    if cfg.has_any_word(search_query, ("price", "pricing", "cost", "quote", "quotation", "estimate", "budget", "charges", "fees", "rate", "rates")):
        parts.append(f"Pricing & Quote: Depends on requirements, features & timeline; advise calling Sales ({sales_phone}) or Head Office ({head_phone})")

    if social_links and cfg.has_any_word(search_query, ("social", "instagram", "insta", "facebook", "fb", "linkedin", "twitter", "youtube", "pinterest", "profile", "profiles")):
        parts.append("Social: " + ", ".join(f"{s.get('label')}: {s.get('url')}" for s in social_links if s.get("url")))

    if cfg.has_any_word(search_query, ("website", "site", "url", "domain")) and not cfg.has_any_word(search_query, ("project", "projects", "portfolio")):
        parts.append("Official Websites: https://www.optimatrix.in/ , https://www.optiinfo.com/")

    return " | ".join(p for p in parts if p)


def _trim_conversation_history(messages: list[dict[str, Any]], current_query: str, user_name: str) -> list[dict[str, str]]:
    user_is_latin = not bool(re.search(r"[\u0900-\u0DFF\u4E00-\u9FFF\u0600-\u06FF]", current_query))
    trimmed: list[dict[str, str]] = []
    history_chars = 0
    history_slice = messages[-cfg.MAX_HISTORY_MESSAGES :]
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


def retrieve_earlier_conversation_snippets(
    query: str,
    chat_id: str | None,
    ordered_sessions: list[dict[str, Any]] | None,
    current_messages: list[dict[str, Any]] | None = None,
    top_k: int = 3,
    max_chars: int = 300,
) -> list[str]:
    """Retrieve top-k term-overlap snippets from the client's OTHER chats (and trimmed turns)."""
    q_tokens = set(cfg.tokenize(query))
    if not q_tokens:
        return []

    scored: list[tuple[int, int, str]] = []
    seen_texts: set[str] = set()

    if ordered_sessions:
        for sess in ordered_sessions:
            if not isinstance(sess, dict):
                continue
            sid = sess.get("id")
            if chat_id and sid == chat_id:
                continue
            updated = int(sess.get("updated") or 0)
            for m in sess.get("messages", []):
                if not isinstance(m, dict):
                    continue
                content = str(m.get("content", "")).strip()
                if not content:
                    continue
                overlap = len(q_tokens & set(cfg.tokenize(content)))
                if overlap <= 0:
                    continue
                snippet = re.sub(r"\s+", " ", content)[:max_chars]
                if snippet in seen_texts:
                    continue
                seen_texts.add(snippet)
                scored.append((overlap, updated, snippet))

    if current_messages and len(current_messages) > cfg.MAX_HISTORY_MESSAGES:
        trimmed_out = current_messages[: -cfg.MAX_HISTORY_MESSAGES]
        for idx, m in enumerate(trimmed_out):
            if not isinstance(m, dict):
                continue
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            overlap = len(q_tokens & set(cfg.tokenize(content)))
            if overlap <= 0:
                continue
            snippet = re.sub(r"\s+", " ", content)[:max_chars]
            if snippet in seen_texts:
                continue
            seen_texts.add(snippet)
            scored.append((overlap, idx, snippet))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]


def _format_memory_context_block(
    user_name: str,
    snippets: list[str],
) -> str:
    blocks: list[str] = []
    if user_name:
        blocks.append(f"Known user name: {user_name}")
    if snippets:
        lines = "\n".join(f"- {s}" for s in snippets)
        blocks.append(f"Relevant earlier conversation:\n{lines}")
    return "\n\n".join(blocks)


def build_rag_messages_with_sources(
    messages: list[dict[str, Any]],
    ordered_sessions: list[dict[str, Any]] | None = None,
    chat_id: str | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Build RAG-grounded chat messages along with the list of retrieved source filenames."""
    identity_msgs = build_identity_or_smalltalk_messages(messages)
    if identity_msgs is not None:
        return identity_msgs, []

    user_msgs = [rag.normalize_hinglish(str(m.get("content", ""))) for m in messages if m.get("role") == "user"]
    user_name = _extract_user_name(messages, ordered_sessions)
    current_query = user_msgs[-1] if user_msgs else ""
    prev_query = user_msgs[-2] if len(user_msgs) >= 2 else ""
    memory_snippets = retrieve_earlier_conversation_snippets(
        current_query,
        chat_id,
        ordered_sessions,
        current_messages=messages,
    )
    memory_block = _format_memory_context_block(user_name, memory_snippets)

    has_topic = cfg.has_any_word(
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

    facts = rag.FACTS.get()
    company_name = facts.get("company_name", "Opti Matrix Solutions")
    official_email = facts.get("official_email", "info@optimatrix.in")
    hr_email = facts.get("hr_email", "hr@optiinfo.com")
    sales_phone = facts.get("sales_phone", "")
    hr_phone = facts.get("hr_phone", "")
    head_phone = facts.get("head_office_phone", "")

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

    hits = rag.INDEX.search(search_query)
    asks_hr = cfg.has_any_word(search_query, ("hr", "job", "jobs", "join", "career", "careers", "hiring", "apply", "resume", "cv", "vacancy", "internship"))
    if asks_hr:
        hits = [h for h in hits if "project" not in h["source"].lower() and "portfolio" not in h["source"].lower()]

    asks_history_date = bool(
        re.search(r"\b(?:when|started|founded|20\d{2}|january|february|march|april|may|june|july|august|september|october|november|december)\b", search_query.lower())
    ) and cfg.has_any_word(search_query, ("opti", "matrix", "optimatrix", "company", "branch", "office", "started", "founded", "history"))
    if asks_history_date and not any(h["source"] == "Company History.txt" for h in hits):
        hist_hits = [h for h in rag.INDEX.search(f"company history {search_query}", top_k=4) if h["source"] == "Company History.txt"]
        if hist_hits:
            hits = (hist_hits[:1] + hits)[: cfg.TOP_K]

    hit_sources = list(dict.fromkeys(h["source"] for h in hits))

    extra_project_context = ""
    if cfg.has_any_word(search_query, ("project", "projects", "portfolio", "wordpress", "html", "html5", "css", "php", "app", "apps", "application", "applications", "mobile")):
        portfolio = facts.get("portfolio", {}) if isinstance(facts.get("portfolio"), dict) else {}
        tech_filters = portfolio.get("tech_filters", {}) if isinstance(portfolio.get("tech_filters"), dict) else {}
        matched_tech = next((v for k, v in tech_filters.items() if re.search(rf"\b{re.escape(k)}\b", search_query.lower())), None)
        asks_app = cfg.has_any_word(search_query, ("app", "apps", "application", "applications", "mobile", "android", "ios"))
        proj_lines: list[str] = []
        if asks_app:
            apps = _load_json_list(rag.INDEX.data_dir / "App Projects.json")
            if apps:
                proj_lines.append(f"Mobile App Projects ({len(apps)} total, App Portfolio: {portfolio.get('app_url', '')}):")
                for p in apps[:8]:
                    proj_lines.append(f"- {p.get('project_name', '')}")
        else:
            webs = _load_json_list(rag.INDEX.data_dir / "Website Projects.json")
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

    is_project_inquiry = bool(_PROJECT_INQUIRY_RE.search(search_query)) or cfg.has_any_word(search_query, _IN_SCOPE_TECH_WORDS)
    in_company_scope = is_project_inquiry and not _is_external_ceo_query(search_query.lower())

    if hits or extra_project_context:
        rag_blocks = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)
        if extra_project_context and rag_blocks:
            context_blocks = f"{rag_blocks}\n\n{extra_project_context.strip()}"[: cfg.MAX_CONTEXT_CHARS]
        elif extra_project_context:
            context_blocks = extra_project_context.strip()[: cfg.MAX_CONTEXT_CHARS]
        else:
            context_blocks = rag_blocks[: cfg.MAX_CONTEXT_CHARS]

        who_m = re.match(
            r"^\s*(?:who|what)\s+(?:is|was|are|won|created|built|invented|wrote|discovered)\s+(?:the\s+)?([a-z0-9][a-z0-9\s]{1,45})\??\s*$",
            search_query.lower(),
        )
        stop_check = {"the", "you", "your", "ceo", "founder", "owner", "opti", "matrix", "hi", "hello", "what", "who", "how", "won", "created", "built"}
        fillers = {"hmm", "hmmm", "ok", "okay", "achha", "accha", "theek", "thik", "hai", "sure", "nice", "cool", "great", "wow", "really", "thanks", "thank", "yes", "yeah", "yep", "no", "nope", "nah", "more", "tell", "explain", "batao", "samjha", "good", "fine", "alright", "please", "sorry"}
        bare_words = (
            [w for w in cfg.tokenize(search_query) if len(w) >= 3 and w not in stop_check and w not in fillers]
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
            if cfg.has_any_word(search_query, ("price", "pricing", "cost", "quote", "quotation", "estimate", "budget", "charges", "fees", "rate", "rates"))
            else ""
        )
        asks_own_website = (
            cfg.has_any_word(search_query, ("website", "site", "url", "domain"))
            and cfg.has_any_word(search_query, ("opti", "matrix", "optimatrix", "official", "your", "company"))
            and not any(h["source"] == "Website Projects.json" for h in hits)
        )
        asks_project_url = cfg.has_any_word(search_query, ("website", "site", "url", "link", "links")) and any(
            h["source"] == "Website Projects.json" for h in hits
        )
        website_note = ""
        if asks_project_url:
            proj_urls = re.findall(r"Link:\s*(https?://[^\s|]+)", context_blocks)
            if proj_urls:
                website_note = f"IMPORTANT: Include the exact project website URL {proj_urls[0]} in your reply. "
            else:
                website_note = "Include the exact website URL from Company Data in your reply. "
        elif asks_own_website and not cfg.has_any_word(search_query, ("project", "projects", "portfolio")):
            website_note = "Include https://www.optimatrix.in/ in your reply. "
        system_prompt = (
            f"You are Opti Matrix AI, the official AI Assistant of {company_name} (IT, Web & Mobile App Development). "
            "Be warm, clear, and concise—answer ONLY what the user asked in 2-5 short sentences or clean bullet points without adding unrelated departments or extra info. "
            f"{hr_note}{price_note}{website_note}"
            "Use conversation context and ONLY facts from Core Facts and Company Data below (reply in English A-Z for English/Hinglish).\n\n"
            f"Core Facts: {core_facts}\n\n"
            + (f"{memory_block}\n\n" if memory_block else "")
            + f"=== COMPANY DATA ===\n{context_blocks}\n=== END COMPANY DATA ==="
        )
    else:
        in_broad_scope = in_company_scope or cfg.has_any_word(search_query, ("you", "your", "me", "my", "i"))
        is_explicit_external = bool(
            re.match(r"^\s*(?:who|what)\s+(?:is|was|are|won|created|built|invented|wrote|discovered)\s+", search_query.lower())
            or re.search(r"\btranslate\b.*\binto\b|\bdistance\s+between\b|\bshould\s+i\s+buy\b", search_query.lower())
            or _is_external_ceo_query(search_query.lower())
            or (
                len(search_query.split()) <= 3
                and not cfg.has_any_word(search_query, ("hmm", "ok", "okay", "achha", "theek", "sure", "nice", "cool", "great", "wow", "really", "thanks", "yes", "no", "more", "batao", "good", "fine", "alright"))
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
            + (f"{memory_block}\n\n" if memory_block else "")
            + f"Company Reference: Bot: Opti Matrix AI | Company: {company_name} | Website: https://www.optimatrix.in/ | "
            f"Founder & CEO: {ceo.get('name', 'Vishal Shah')} | Email: {official_email} | Sales: {sales_phone} | HR: {hr_email} / {hr_phone}"
        )

    trimmed_history = _trim_conversation_history(messages, current_query, user_name)
    return [{"role": "system", "content": system_prompt}, *trimmed_history], hit_sources


def build_rag_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build RAG-augmented message array without source metadata."""
    msgs, _ = build_rag_messages_with_sources(messages)
    return msgs


@dataclass
class ChatPlan:
    route: str
    messages: list[dict[str, str]] = field(default_factory=list)
    hit_sources: list[str] = field(default_factory=list)
    fast_text: str | None = None
    append_suffix: str = ""
    varied_reply: bool = False
    guided_max_tokens: int | None = None


def _inject_guided_memory(
    guided_msgs: list[dict[str, str]],
    query: str,
    chat_id: str | None,
    ordered_sessions: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> list[dict[str, str]]:
    if not guided_msgs or guided_msgs[0].get("role") != "system":
        return guided_msgs
    snippets = retrieve_earlier_conversation_snippets(query, chat_id, ordered_sessions, current_messages=messages)
    user_name = _extract_user_name(messages)
    block = _format_memory_context_block(user_name, snippets)
    if not block:
        return guided_msgs
    updated = [dict(m) for m in guided_msgs]
    updated[0]["content"] = f"{updated[0]['content']}\n\n{block}"
    return updated


def prepare_chat_plan(
    messages: list[dict[str, Any]],
    chat_id: str | None,
    ordered_sessions: list[dict[str, Any]],
) -> ChatPlan:
    """Determine routing, guided context, or RAG retrieval for a chat request."""
    company_name = rag.FACTS.get().get("company_name", "Opti Matrix Solutions")
    last_raw = str(messages[-1].get("content", "")) if messages else ""

    memory_text = try_fast_memory_response(messages, chat_id, ordered_sessions)
    if memory_text is not None:
        if cfg.ENABLE_MEMORY_FAST_PATH:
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

    if cfg.ENABLE_FAQ_FAST_PATH:
        faq_text = try_fast_faq_response(messages)
        if faq_text is not None:
            return ChatPlan(route="faq", fast_text=faq_text)

    project_text = try_fast_project_response(messages)
    if project_text is not None:
        if cfg.ENABLE_PROJECT_FAST_PATH:
            return ChatPlan(route="project", fast_text=project_text)
        list_start = project_text.find("### ")
        if list_start != -1:
            return ChatPlan(
                route="project_hybrid",
                messages=_inject_guided_memory(
                    [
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
                    last_raw,
                    chat_id,
                    ordered_sessions,
                    messages,
                ),
                append_suffix=project_text[list_start:].strip(),
                guided_max_tokens=55,
            )
        return ChatPlan(
            route="project_llm",
            messages=_inject_guided_memory(
                [
                    {
                        "role": "system",
                        "content": (
                            f"You are Opti Matrix AI, the official AI Assistant of {company_name}. "
                            "Respond naturally using the Verified Project Data below.\n\n"
                            f"Verified Project Data:\n{project_text[:min(cfg.MAX_CONTEXT_CHARS, 1100)]}"
                        ),
                    },
                    {"role": "user", "content": last_raw},
                ],
                last_raw,
                chat_id,
                ordered_sessions,
                messages,
            ),
            guided_max_tokens=220,
        )

    unavailable_text = try_fast_unavailable_fact_response(messages)
    if unavailable_text is not None:
        return ChatPlan(
            route="unavailable_guard",
            messages=_inject_guided_memory(
                [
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
                last_raw,
                chat_id,
                ordered_sessions,
                messages,
            ),
            varied_reply=True,
        )

    identity_msgs = build_identity_or_smalltalk_messages(messages)
    if identity_msgs is not None:
        return ChatPlan(
            route="identity_or_guard",
            messages=_inject_guided_memory(identity_msgs, last_raw, chat_id, ordered_sessions, messages),
            varied_reply=True,
        )

    rag_messages, hit_sources = build_rag_messages_with_sources(messages, ordered_sessions, chat_id=chat_id)
    return ChatPlan(
        route="llm" if hit_sources else "no_context",
        messages=rag_messages,
        hit_sources=hit_sources,
    )
