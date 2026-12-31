"""
FastAPI entrypoint for the Opti Matrix RAG backend + llama.cpp proxy.

Run directly with:
    python ./backend/server.py
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
import hashlib
import json
import math
import os
import threading
import time
from typing import Any, AsyncIterator
import urllib.parse
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

import config as cfg
import intents
import memory_db
import rag

# Re-export core symbols for direct imports and unit tests.
INDEX = rag.INDEX
FACTS = rag.FACTS
CompanyIndex = rag.CompanyIndex
FactsStore = rag.FactsStore
ThinkTagStreamFilter = rag.ThinkTagStreamFilter
strip_think_tags = rag.strip_think_tags
chunk_text = rag.chunk_text
normalize_hinglish = rag.normalize_hinglish
stem_word = cfg.stem_word
tokenize = cfg.tokenize
has_any_word = cfg.has_any_word

DEFAULT_MODEL = cfg.DEFAULT_MODEL
MAX_BODY_BYTES = cfg.MAX_BODY_BYTES
MAX_SESSIONS = cfg.MAX_SESSIONS
TOP_K = cfg.TOP_K
ENABLE_FAQ_FAST_PATH = cfg.ENABLE_FAQ_FAST_PATH
ENABLE_PROJECT_FAST_PATH = cfg.ENABLE_PROJECT_FAST_PATH
ENABLE_MEMORY_FAST_PATH = cfg.ENABLE_MEMORY_FAST_PATH
ENABLE_RESPONSE_CACHE = cfg.ENABLE_RESPONSE_CACHE
ENABLE_DENSE_EMBEDDINGS = cfg.ENABLE_DENSE_EMBEDDINGS
RATE_LIMIT_PER_MIN = cfg.RATE_LIMIT_PER_MIN
LLM_MAX_CONCURRENCY = cfg.LLM_MAX_CONCURRENCY
LLM_QUEUE_TIMEOUT = cfg.LLM_QUEUE_TIMEOUT

SESSION_LOCK = intents.SESSION_LOCK
SESSION_MEMORY = intents.SESSION_MEMORY
update_session_memory = intents.update_session_memory
_extract_user_name = intents._extract_user_name
try_fast_project_response = intents.try_fast_project_response
try_fast_memory_response = intents.try_fast_memory_response
try_fast_faq_response = intents.try_fast_faq_response
build_identity_or_smalltalk_messages = intents.build_identity_or_smalltalk_messages
build_rag_messages_with_sources = intents.build_rag_messages_with_sources
build_rag_messages = intents.build_rag_messages
prepare_chat_plan = intents.prepare_chat_plan


CACHE_LOCK = threading.Lock()
RESPONSE_CACHE: OrderedDict[str, str] = OrderedDict()


class SlidingWindowRateLimiter:
    """Thread-safe per-IP 60-second sliding-window rate limiter."""

    def __init__(self, max_ips: int = 10000) -> None:
        self._max_ips = max_ips
        self._lock = threading.Lock()
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, ip: str, limit_per_min: int) -> tuple[bool, int]:
        if limit_per_min <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._hits.get(ip)
            if dq is None:
                dq = deque()
                self._hits[ip] = dq
            else:
                self._hits.move_to_end(ip)
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit_per_min:
                retry_after = max(1, math.ceil(60.0 - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            while len(self._hits) > self._max_ips:
                self._hits.popitem(last=False)
            return True, 0

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


RATE_LIMITER = SlidingWindowRateLimiter()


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
        while len(RESPONSE_CACHE) > cfg.MAX_CACHE_ENTRIES:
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
    cfg.logger.info(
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


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    xri = request.headers.get("x-real-ip")
    if xri:
        return xri.strip()
    return request.client.host if request.client else "unknown"


async def check_llama_health(
    client: httpx.AsyncClient | None = None,
    timeout: float | None = None,
) -> str:
    """Check llama-server `/v1/models` reachability within `timeout` seconds."""
    eff_timeout = timeout if timeout is not None else cfg.LLAMA_HEALTH_TIMEOUT
    parsed = urllib.parse.urlsplit(cfg.LLAMA_CHAT_URL)
    models_url = f"{parsed.scheme}://{parsed.netloc}/v1/models"

    async def _probe() -> str:
        req_timeout = httpx.Timeout(eff_timeout)
        if client is not None:
            resp = await client.get(models_url, timeout=req_timeout)
            return "up" if 200 <= resp.status_code < 300 else "down"
        async with httpx.AsyncClient(timeout=req_timeout) as temp_client:
            resp = await temp_client.get(models_url)
            return "up" if 200 <= resp.status_code < 300 else "down"

    try:
        return await asyncio.wait_for(_probe(), timeout=eff_timeout + 0.1)
    except Exception:
        return "down"


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    cfg.COMPANY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    intents.load_persisted_memory()
    rag.INDEX.ensure_fresh(background_dense=True)
    if rag.INDEX.file_count == 0:
        cfg.logger.warning("Company data directory is empty (0 indexable files): %s", cfg.COMPANY_DATA_DIR)
    fastapi_app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
    )
    fastapi_app.state.llm_semaphore = asyncio.Semaphore(LLM_MAX_CONCURRENCY)
    cfg.logger.info(
        "Opti Matrix RAG backend ready on http://%s:%d (files=%d, chunks=%d, dense=%s, llm_slots=%d, rpm=%d)",
        cfg.HOST,
        cfg.PORT,
        rag.INDEX.file_count,
        len(rag.INDEX.chunks),
        rag.INDEX.dense_status,
        LLM_MAX_CONCURRENCY,
        RATE_LIMIT_PER_MIN,
    )
    try:
        yield
    finally:
        await fastapi_app.state.http_client.aclose()


app = FastAPI(
    title="Opti Matrix RAG Backend",
    version="2.1.0",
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


# Add body limiter first so CORSMiddleware stays outermost (including on 413/400/429 errors).
app.add_middleware(MaxBodySizeMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in cfg.ALLOWED_ORIGINS else cfg.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    msg = str(exc.errors()[0].get("msg", "Invalid JSON")) if exc.errors() else "Invalid JSON"
    return JSONResponse(status_code=400, content={"error": "Invalid request payload", "detail": msg})


def _get_http_client(request: Request) -> httpx.AsyncClient | None:
    return getattr(request.app.state, "http_client", None)


def _get_llm_semaphore(request: Request) -> asyncio.Semaphore:
    sem = getattr(request.app.state, "llm_semaphore", None)
    if sem is None:
        sem = asyncio.Semaphore(LLM_MAX_CONCURRENCY)
        request.app.state.llm_semaphore = sem
    return sem


def _sync_runtime_overrides() -> None:
    """Keep config/rag aligned if module-level overrides are patched in tests."""
    rag.INDEX = INDEX
    rag.FACTS = FACTS
    cfg.ENABLE_FAQ_FAST_PATH = ENABLE_FAQ_FAST_PATH
    cfg.ENABLE_PROJECT_FAST_PATH = ENABLE_PROJECT_FAST_PATH
    cfg.ENABLE_MEMORY_FAST_PATH = ENABLE_MEMORY_FAST_PATH
    cfg.ENABLE_RESPONSE_CACHE = ENABLE_RESPONSE_CACHE
    cfg.ENABLE_DENSE_EMBEDDINGS = ENABLE_DENSE_EMBEDDINGS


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
    _sync_runtime_overrides()
    rag.INDEX.ensure_fresh(background_dense=True)
    llama_state = await check_llama_health(_get_http_client(request))
    return {
        "status": "ok",
        "llama": llama_state,
        "company_data_dir": str(cfg.COMPANY_DATA_DIR),
        "files_indexed": rag.INDEX.file_count,
        "chunks_indexed": len(rag.INDEX.chunks),
        "dense_embeddings": bool(len(rag.INDEX.dense_vecs) > 0),
        "dense_status": rag.INDEX.dense_status,
        "llama_url": cfg.LLAMA_CHAT_URL,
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


def _authenticate_client_token(request: Request) -> str | None:
    """Validate X-Client-Token header against SQLite client hashes."""
    token = request.headers.get("x-client-token")
    return memory_db.verify_client_token(token, cfg.MEMORY_DB_PATH)


@app.post("/v1/client/register")
async def register_client_endpoint() -> dict[str, str]:
    """Generate a new client token, store only its SHA-256 hash, and return it once."""
    memory_db.init_db(cfg.MEMORY_DB_PATH)
    token = memory_db.register_client(cfg.MEMORY_DB_PATH)
    return {"client_token": token}


@app.delete("/v1/memory", summary="Clear memory")
async def clear_memory(request: Request) -> JSONResponse:
    """Clear all stored chats and messages for the calling client."""
    client_key_hash = _authenticate_client_token(request)
    if client_key_hash is None:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    deleted = intents.clear_client_memory(client_key_hash)
    return JSONResponse(status_code=200, content={"status": "cleared", "deleted_chats": deleted})


@app.delete("/v1/memory/{chat_id}", summary="Delete chat memory")
async def delete_chat_memory_endpoint(chat_id: str, request: Request) -> JSONResponse:
    """Delete stored rows for a single chat belonging to the calling client."""
    client_key_hash = _authenticate_client_token(request)
    if client_key_hash is None:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    deleted = intents.delete_chat_from_memory(client_key_hash, chat_id)
    return JSONResponse(status_code=200, content={"status": "deleted", "deleted_chats": deleted})


async def _open_upstream(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    stream: bool,
) -> httpx.Response:
    req = client.build_request(
        "POST",
        cfg.LLAMA_CHAT_URL,
        json=payload,
        headers={"Content-Type": "application/json"},
    )
    return await client.send(req, stream=stream)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Response:
    _sync_runtime_overrides()
    request_id = uuid.uuid4().hex[:8]
    start_time = time.perf_counter()

    allowed, retry_after = RATE_LIMITER.allow(_client_ip(request), RATE_LIMIT_PER_MIN)
    if not allowed:
        _log_request(request_id, "rate_limited", [], start_time, 429)
        return JSONResponse(
            status_code=429,
            content={"error": "Rate limit exceeded. Please wait a moment and try again."},
            headers={"Retry-After": str(retry_after)},
        )

    raw_token = request.headers.get("x-client-token")
    client_key_hash: str | None = None
    if raw_token is not None:
        client_key_hash = memory_db.verify_client_token(raw_token, cfg.MEMORY_DB_PATH)
        if client_key_hash is None:
            _log_request(request_id, "unauthorized", [], start_time, 401)
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    messages = [m for m in body.messages if isinstance(m, dict)]
    stream = bool(body.stream)
    # Old body.client_id values are no longer accepted; memory requires a verified X-Client-Token.
    ordered_sessions = (
        intents.update_session_memory(
            client_key_hash,
            body.chat_id,
            messages,
            [s for s in body.sessions if isinstance(s, dict)] if isinstance(body.sessions, list) else None,
        )
        if client_key_hash is not None
        else []
    )
    model_name = str(body.model or DEFAULT_MODEL)

    plan = intents.prepare_chat_plan(messages, body.chat_id, ordered_sessions)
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
        "max_tokens": _clamp_int(body.max_tokens, default_tokens, 1, cfg.MAX_TOKENS_CAP),
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    cache_material = json.dumps(
        {
            "version": rag.INDEX.version,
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

    sem = _get_llm_semaphore(request)
    try:
        await asyncio.wait_for(sem.acquire(), timeout=LLM_QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        _log_request(request_id, plan.route, plan.hit_sources, start_time, 503)
        return JSONResponse(status_code=503, content={"error": "Model server busy. Please retry shortly."})

    client = _get_http_client(request)
    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0))

    try:
        upstream_resp = await _open_upstream(client, upstream_payload, stream=stream)
        if upstream_resp.status_code == 400 and len(plan.messages) >= 2:
            cfg.logger.warning("Upstream HTTP 400 (likely context overflow); retrying with compact prompt")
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
        cfg.logger.warning("Upstream connection error: %s", exc)
        if owns_client:
            await client.aclose()
        sem.release()
        _log_request(request_id, plan.route, plan.hit_sources, start_time, 502)
        return JSONResponse(status_code=502, content={"error": "Upstream model server unavailable"})
    except BaseException:
        if owns_client:
            await client.aclose()
        sem.release()
        raise

    if upstream_resp.status_code >= 400:
        status_code = upstream_resp.status_code
        await upstream_resp.aclose()
        if owns_client:
            await client.aclose()
        sem.release()
        cfg.logger.warning("Upstream HTTP error: status=%s", status_code)
        _log_request(request_id, plan.route, plan.hit_sources, start_time, status_code)
        return JSONResponse(status_code=status_code, content={"error": "Upstream model server error"})

    if stream:
        async def _sse_proxy() -> AsyncIterator[bytes]:
            collected: list[str] = []
            saw_done = False
            suffix_emitted = False
            completed_cleanly = False
            think_filter = rag.ThinkTagStreamFilter()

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
                                    choice["delta"] = {}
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
                            cfg.logger.warning("Malformed SSE chunk from upstream")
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
                cfg.logger.info("Client disconnected during SSE stream")
                raise
            finally:
                await upstream_resp.aclose()
                if owns_client:
                    await client.aclose()
                sem.release()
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
            cleaned_content = rag.strip_think_tags(raw_content)
            if plan.append_suffix:
                cleaned_content = f"{cleaned_content}\n\n{plan.append_suffix}".strip()
            msg_obj["content"] = cleaned_content
            if cleaned_content and status_code == 200 and not skip_cache:
                _cache_put(cache_key, cleaned_content)
        _log_request(request_id, plan.route, plan.hit_sources, start_time, status_code)
        return JSONResponse(status_code=status_code, content=parsed_body)
    except Exception:
        cfg.logger.exception("Failed to parse non-streaming upstream response")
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
        sem.release()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=cfg.HOST,
        port=cfg.PORT,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
        access_log=True,
    )
