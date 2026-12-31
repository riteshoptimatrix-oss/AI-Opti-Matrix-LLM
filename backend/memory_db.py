"""
SQLite persistence and token hashing for client-scoped session memory.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any

import config as cfg


_DB_LOCK = threading.Lock()
_LAST_PURGE_MONOTONIC: float = 0.0
_PURGE_INTERVAL_SECONDS = 3600.0


def hash_token(token: str) -> str:
    """Return hex SHA-256 hash of a raw client token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create SQLite tables if missing and run startup retention purge."""
    path = db_path or cfg.MEMORY_DB_PATH
    with _DB_LOCK:
        conn = _connect(path)
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS clients (
                        client_key_hash TEXT PRIMARY KEY,
                        created INTEGER NOT NULL,
                        last_seen INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS chats (
                        client_key_hash TEXT NOT NULL,
                        chat_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        updated INTEGER NOT NULL,
                        PRIMARY KEY (client_key_hash, chat_id)
                    );
                    CREATE TABLE IF NOT EXISTS messages (
                        client_key_hash TEXT NOT NULL,
                        chat_id TEXT NOT NULL,
                        position INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        message_id TEXT,
                        ts INTEGER,
                        PRIMARY KEY (client_key_hash, chat_id, position)
                    );
                    CREATE INDEX IF NOT EXISTS idx_chats_updated
                        ON chats (client_key_hash, updated);
                    """
                )
        finally:
            conn.close()
    purge_expired(db_path=path, force=True)


def register_client(db_path: Path | None = None) -> str:
    """Generate a new client token, persist only its SHA-256 hash, and return the raw token once."""
    path = db_path or cfg.MEMORY_DB_PATH
    token = secrets.token_urlsafe(32)
    key_hash = hash_token(token)
    now_ms = int(time.time() * 1000)
    with _DB_LOCK:
        conn = _connect(path)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO clients (client_key_hash, created, last_seen) VALUES (?, ?, ?)",
                    (key_hash, now_ms, now_ms),
                )
        finally:
            conn.close()
    return token


def verify_client_token(token: str | None, db_path: Path | None = None) -> str | None:
    """Verify a raw X-Client-Token against stored hashes, refresh last_seen, and return its hash."""
    if not token or not token.strip():
        return None
    key_hash = hash_token(token.strip())
    path = db_path or cfg.MEMORY_DB_PATH
    if not path.exists():
        return None
    now_ms = int(time.time() * 1000)
    with _DB_LOCK:
        conn = _connect(path)
        try:
            with conn:
                cur = conn.execute(
                    "UPDATE clients SET last_seen = ? WHERE client_key_hash = ?",
                    (now_ms, key_hash),
                )
            return key_hash if (cur.rowcount or 0) > 0 else None
        finally:
            conn.close()


def purge_expired(db_path: Path | None = None, force: bool = False) -> None:
    """Delete chats, messages, and clients older than MEMORY_RETENTION_DAYS (at most hourly unless forced)."""
    global _LAST_PURGE_MONOTONIC
    now_mono = time.monotonic()
    if not force and (now_mono - _LAST_PURGE_MONOTONIC) < _PURGE_INTERVAL_SECONDS:
        return
    path = db_path or cfg.MEMORY_DB_PATH
    if not path.exists():
        return
    cutoff_ms = int(time.time() * 1000) - (cfg.MEMORY_RETENTION_DAYS * 86400 * 1000)
    with _DB_LOCK:
        if not force and (time.monotonic() - _LAST_PURGE_MONOTONIC) < _PURGE_INTERVAL_SECONDS:
            return
        conn = _connect(path)
        try:
            with conn:
                conn.execute(
                    """
                    DELETE FROM messages
                    WHERE (client_key_hash, chat_id) IN (
                        SELECT client_key_hash, chat_id FROM chats WHERE updated < ?
                    )
                    """,
                    (cutoff_ms,),
                )
                conn.execute("DELETE FROM chats WHERE updated < ?", (cutoff_ms,))
                conn.execute(
                    """
                    DELETE FROM messages
                    WHERE client_key_hash IN (
                        SELECT client_key_hash FROM clients WHERE last_seen < ?
                    )
                    """,
                    (cutoff_ms,),
                )
                conn.execute(
                    """
                    DELETE FROM chats
                    WHERE client_key_hash IN (
                        SELECT client_key_hash FROM clients WHERE last_seen < ?
                    )
                    """,
                    (cutoff_ms,),
                )
                conn.execute("DELETE FROM clients WHERE last_seen < ?", (cutoff_ms,))
            _LAST_PURGE_MONOTONIC = time.monotonic()
        finally:
            conn.close()


def load_all_sessions(db_path: Path | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all persisted sessions from SQLite into the in-memory index."""
    path = db_path or cfg.MEMORY_DB_PATH
    if not path.exists():
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    with _DB_LOCK:
        conn = _connect(path)
        try:
            chat_rows = conn.execute(
                "SELECT client_key_hash, chat_id, title, updated FROM chats ORDER BY updated ASC"
            ).fetchall()
            for key_hash, chat_id, title, updated in chat_rows:
                out.setdefault(key_hash, {})[chat_id] = {
                    "id": chat_id,
                    "title": title,
                    "updated": int(updated),
                    "messages": [],
                }
            msg_rows = conn.execute(
                "SELECT client_key_hash, chat_id, role, content, message_id, ts "
                "FROM messages ORDER BY client_key_hash, chat_id, position ASC"
            ).fetchall()
            for key_hash, chat_id, role, content, message_id, ts in msg_rows:
                sess = out.get(key_hash, {}).get(chat_id)
                if sess is None:
                    continue
                item: dict[str, Any] = {"role": role, "content": content}
                if message_id:
                    item["id"] = message_id
                if ts is not None:
                    item["timestamp"] = ts
                sess["messages"].append(item)
        finally:
            conn.close()
    return out


def save_client_sessions(
    client_key_hash: str,
    ns_store: dict[str, dict[str, Any]],
    db_path: Path | None = None,
) -> None:
    """Persist a client's chats and messages in a single transaction."""
    path = db_path or cfg.MEMORY_DB_PATH
    now_ms = int(time.time() * 1000)
    with _DB_LOCK:
        conn = _connect(path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO clients (client_key_hash, created, last_seen)
                    VALUES (?, ?, ?)
                    ON CONFLICT(client_key_hash) DO UPDATE SET last_seen = excluded.last_seen
                    """,
                    (client_key_hash, now_ms, now_ms),
                )
                active_ids = list(ns_store.keys())
                if active_ids:
                    placeholders = ",".join("?" for _ in active_ids)
                    conn.execute(
                        f"DELETE FROM messages WHERE client_key_hash = ? AND chat_id NOT IN ({placeholders})",
                        (client_key_hash, *active_ids),
                    )
                    conn.execute(
                        f"DELETE FROM chats WHERE client_key_hash = ? AND chat_id NOT IN ({placeholders})",
                        (client_key_hash, *active_ids),
                    )
                else:
                    conn.execute("DELETE FROM messages WHERE client_key_hash = ?", (client_key_hash,))
                    conn.execute("DELETE FROM chats WHERE client_key_hash = ?", (client_key_hash,))

                for chat_id, sess in ns_store.items():
                    conn.execute(
                        """
                        INSERT INTO chats (client_key_hash, chat_id, title, updated)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(client_key_hash, chat_id) DO UPDATE SET
                            title = excluded.title,
                            updated = excluded.updated
                        """,
                        (client_key_hash, chat_id, str(sess.get("title") or "Untitled"), int(sess.get("updated") or now_ms)),
                    )
                    conn.execute(
                        "DELETE FROM messages WHERE client_key_hash = ? AND chat_id = ?",
                        (client_key_hash, chat_id),
                    )
                    msg_params = []
                    for pos, msg in enumerate(sess.get("messages", [])):
                        ts_val = msg.get("timestamp")
                        try:
                            ts_int = int(ts_val) if ts_val is not None else None
                        except (TypeError, ValueError):
                            ts_int = None
                        msg_params.append(
                            (
                                client_key_hash,
                                chat_id,
                                pos,
                                str(msg.get("role", "user")),
                                str(msg.get("content", "")),
                                str(msg["id"]) if msg.get("id") else None,
                                ts_int,
                            )
                        )
                    if msg_params:
                        conn.executemany(
                            """
                            INSERT INTO messages (client_key_hash, chat_id, position, role, content, message_id, ts)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            msg_params,
                        )
        finally:
            conn.close()
    purge_expired(db_path=path, force=False)


def delete_client_memory(client_key_hash: str, db_path: Path | None = None) -> int:
    """Delete all stored chats and messages for a client, returning deleted chat count."""
    path = db_path or cfg.MEMORY_DB_PATH
    if not path.exists():
        return 0
    with _DB_LOCK:
        conn = _connect(path)
        try:
            with conn:
                conn.execute("DELETE FROM messages WHERE client_key_hash = ?", (client_key_hash,))
                cur = conn.execute("DELETE FROM chats WHERE client_key_hash = ?", (client_key_hash,))
                return cur.rowcount or 0
        finally:
            conn.close()


def delete_chat_memory(client_key_hash: str, chat_id: str, db_path: Path | None = None) -> int:
    """Delete a single chat's rows for a client, returning deleted chat count."""
    path = db_path or cfg.MEMORY_DB_PATH
    if not path.exists():
        return 0
    with _DB_LOCK:
        conn = _connect(path)
        try:
            with conn:
                conn.execute(
                    "DELETE FROM messages WHERE client_key_hash = ? AND chat_id = ?",
                    (client_key_hash, chat_id),
                )
                cur = conn.execute(
                    "DELETE FROM chats WHERE client_key_hash = ? AND chat_id = ?",
                    (client_key_hash, chat_id),
                )
                return cur.rowcount or 0
        finally:
            conn.close()
