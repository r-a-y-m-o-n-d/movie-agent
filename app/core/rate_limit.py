"""Simple rate limiting helpers for HTTP and WebSocket chat endpoints."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict

from fastapi import HTTPException, Request, WebSocket, status

import app.core.redis as redis_core

_WINDOW_SECONDS = 60
_memory_counters: dict[str, tuple[int, float]] = {}
_memory_lock = asyncio.Lock()
_ws_connections_by_ip: defaultdict[str, int] = defaultdict(int)


def _now() -> float:
    return time.time()


def _window_bucket(now: float) -> int:
    return int(now // _WINDOW_SECONDS)


def client_ip_from_request(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def client_ip_from_websocket(websocket: WebSocket) -> str:
    forwarded = websocket.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return websocket.client.host if websocket.client else "unknown"


async def _increment_counter(scope: str, key: str, limit_per_minute: int) -> bool:
    bucket = _window_bucket(_now())
    counter_key = f"rl:{scope}:{key}:{bucket}"
    redis_client = redis_core.redis_client
    if redis_client is not None:
        count = await redis_client.incr(counter_key)
        if count == 1:
            await redis_client.expire(counter_key, _WINDOW_SECONDS)
        return int(count) <= limit_per_minute

    now = _now()
    expires_at = (bucket + 1) * _WINDOW_SECONDS
    async with _memory_lock:
        current_count, current_expiry = _memory_counters.get(counter_key, (0, expires_at))
        if now > current_expiry:
            current_count = 0
            current_expiry = expires_at
        current_count += 1
        _memory_counters[counter_key] = (current_count, current_expiry)
        return current_count <= limit_per_minute


async def enforce_chat_http_rate_limit(
    request: Request,
    *,
    identifier: str,
    enabled: bool,
    limit_per_minute: int,
) -> None:
    if not enabled:
        return
    allowed = await _increment_counter("chat_http", identifier, limit_per_minute)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry shortly.",
        )


async def enforce_chat_ws_rate_limit(
    websocket: WebSocket,
    *,
    identifier: str,
    enabled: bool,
    limit_per_minute: int,
) -> bool:
    if not enabled:
        return True
    return await _increment_counter("chat_ws", identifier, limit_per_minute)


def can_open_ws_connection(ip: str, *, enabled: bool, max_connections: int) -> bool:
    if not enabled:
        return True
    return _ws_connections_by_ip[ip] < max_connections


def register_ws_connection(ip: str, *, enabled: bool) -> None:
    if enabled:
        _ws_connections_by_ip[ip] += 1


def release_ws_connection(ip: str, *, enabled: bool) -> None:
    if not enabled:
        return
    if _ws_connections_by_ip[ip] > 1:
        _ws_connections_by_ip[ip] -= 1
        return
    _ws_connections_by_ip.pop(ip, None)
