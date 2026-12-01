"""Pure ASGI middleware for X-Request-Id correlation and HTTP timing logs."""

from __future__ import annotations

import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.logging_config import log_http_request


class RequestContextMiddleware:
    """Attach X-Request-Id to request state & response headers without buffering streams."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers_raw = scope.get("headers", [])
        incoming_id: str | None = None
        for key, value in headers_raw:
            if key.lower() == b"x-request-id":
                decoded = value.decode("latin-1").strip()
                if decoded and len(decoded) <= 128:
                    incoming_id = decoded
                break

        request_id = incoming_id or uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        start = time.perf_counter()
        status_code = 500
        method = str(scope.get("method", ""))
        path = str(scope.get("path", ""))

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = max(0, round((time.perf_counter() - start) * 1000))
            log_http_request(
                request_id=request_id,
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
            )
