"""Unified NDJSON streaming helpers with idle heartbeats.

All six streaming endpoints use these headers and wrap their generator in a
heartbeat pump. A line ``{"type":"heartbeat","ts":<epoch_ms>}`` is emitted
whenever no real line has been produced for the interval (default 10 s), so
proxies (Cloudflare Tunnel, nginx, Caddy) see steady bytes during long model
or tool waits instead of timing the request out.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import queue
import threading
import time
from typing import Any, AsyncIterator, Dict, Iterator, Optional

from fastapi.responses import StreamingResponse

from .access import redact_host_paths

NDJSON_MEDIA_TYPE = "application/x-ndjson; charset=utf-8"
NDJSON_HEADERS: Dict[str, str] = {
    "Cache-Control": "no-store, no-transform",
    "X-Accel-Buffering": "no",
    "X-Content-Type-Options": "nosniff",
}

#: Default idle interval (seconds) before a heartbeat line is emitted.
HEARTBEAT_SECONDS = 10.0


def _heartbeat_interval(heartbeat_seconds: Optional[float] = None) -> float:
    if heartbeat_seconds is not None:
        return max(0.01, float(heartbeat_seconds))
    raw = os.environ.get("TALOS_NDJSON_HEARTBEAT_SECONDS", "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return max(0.01, value)
        except ValueError:
            pass
    return max(0.01, float(HEARTBEAT_SECONDS))


def heartbeat_line() -> str:
    return json.dumps(
        {"type": "heartbeat", "ts": int(time.time() * 1000)},
        separators=(",", ":"),
    ) + "\n"


def _format_item(item: Any) -> Any:
    """Redact host paths from a stream line in public mode."""
    if isinstance(item, str):
        return redact_host_paths(item)
    if isinstance(item, (bytes, bytearray)):
        try:
            text = bytes(item).decode("utf-8")
        except UnicodeDecodeError:
            return item
        return redact_host_paths(text).encode("utf-8")
    if isinstance(item, dict):
        return redact_host_paths(json.dumps(item, ensure_ascii=False)) + "\n"
    return item


def _sync_heartbeat(iterator: Iterator[Any], interval: float) -> Iterator[Any]:
    events: "queue.Queue[tuple]" = queue.Queue()

    def pump() -> None:
        try:
            for item in iterator:
                events.put(("item", item))
        except BaseException as exc:  # noqa: BLE001 — re-raised to consumer
            events.put(("error", exc))
        finally:
            events.put(("end", None))

    worker = threading.Thread(target=pump, name="talos-ndjson-pump", daemon=True)
    worker.start()
    try:
        while True:
            try:
                kind, payload = events.get(timeout=interval)
            except queue.Empty:
                yield heartbeat_line()
                continue
            if kind == "item":
                yield _format_item(payload)
            elif kind == "error":
                raise payload
            else:
                return
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 — teardown must not mask
                pass


async def _async_heartbeat(iterator: AsyncIterator[Any], interval: float
                           ) -> AsyncIterator[Any]:
    events: "asyncio.Queue[tuple]" = asyncio.Queue()

    async def pump() -> None:
        try:
            async for item in iterator:
                await events.put(("item", item))
        except BaseException as exc:  # noqa: BLE001 — re-raised to consumer
            await events.put(("error", exc))
        finally:
            await events.put(("end", None))

    task = asyncio.create_task(pump())
    try:
        while True:
            try:
                kind, payload = await asyncio.wait_for(events.get(), timeout=interval)
            except asyncio.TimeoutError:
                yield heartbeat_line()
                continue
            if kind == "item":
                yield _format_item(payload)
            elif kind == "error":
                raise payload
            else:
                return
    finally:
        if not task.done():
            task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        aclose = getattr(iterator, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:  # noqa: BLE001
                pass


def heartbeat_stream(iterator: Any, *, heartbeat_seconds: Optional[float] = None
                     ) -> Any:
    """Wrap a sync or async line iterator in the idle-heartbeat pump."""
    interval = _heartbeat_interval(heartbeat_seconds)
    if inspect.isasyncgen(iterator) or hasattr(iterator, "__aiter__"):
        return _async_heartbeat(iterator, interval)
    return _sync_heartbeat(iterator, interval)


def ndjson_response(iterator: Any, *,
                    heartbeat_seconds: Optional[float] = None) -> StreamingResponse:
    """A StreamingResponse with the standard NDJSON headers and heartbeats."""
    return StreamingResponse(
        heartbeat_stream(iterator, heartbeat_seconds=heartbeat_seconds),
        media_type=NDJSON_MEDIA_TYPE,
        headers=dict(NDJSON_HEADERS),
    )


def ndjson_rejection(event: Dict[str, Any]) -> StreamingResponse:
    """A one-line NDJSON response for a request rejected before a run exists."""
    def _one() -> Iterator[str]:
        yield json.dumps(event, ensure_ascii=False) + "\n"

    return ndjson_response(_one())
