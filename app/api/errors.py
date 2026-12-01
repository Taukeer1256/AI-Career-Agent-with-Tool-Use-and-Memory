"""Consistent JSON exception handlers with request_id correlation and safe error messages."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.logging_config import redact_secrets

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global HTTPException, RequestValidationError, and fallback 500 handlers."""

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        message = redact_secrets(str(exc.detail))
        payload: dict[str, Any] = {
            "detail": exc.detail,
            "error": {
                "code": _status_to_code(exc.status_code),
                "status_code": exc.status_code,
                "message": message,
                "request_id": request_id,
            },
        }
        return JSONResponse(
            status_code=exc.status_code,
            content=payload,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        details = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": details,
                "error": {
                    "code": "validation_error",
                    "status_code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "message": "Request validation failed.",
                    "details": details,
                    "request_id": request_id,
                },
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled error on %s %s (request_id=%s)", request.method, request.url.path, request_id
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal server error",
                "error": {
                    "code": "internal_error",
                    "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "message": f"An unexpected internal error occurred ({type(exc).__name__}).",
                    "request_id": request_id,
                },
            },
        )


def _status_to_code(status_code: int) -> str:
    """Map HTTP status codes to concise machine-readable error codes."""
    mapping = {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        409: "conflict",
        413: "payload_too_large",
        422: "validation_error",
        429: "rate_limit_exceeded",
        502: "bad_gateway",
        503: "service_unavailable",
    }
    return mapping.get(status_code, "http_error")
