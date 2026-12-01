"""Structured JSON logging, secret redaction, and agent step telemetry."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

step_logger = logging.getLogger("app.agent.steps")
http_logger = logging.getLogger("app.http")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-ant-[A-Za-z0-9\-_]{6,}"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.=]{6,}", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(r"(api[_-]?key\s*[:=]\s*['\"]?)[A-Za-z0-9\-_]{4,}", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: str) -> str:
    """Mask accidental secret tokens or API keys in log strings."""
    sanitized = text
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class JsonLogFormatter(logging.Formatter):
    """Formats standard Python log records as single-line JSON with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        message = redact_secrets(record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_logging(log_level: str) -> None:
    """Configure root logging with structured JSON formatting."""
    level = getattr(logging, log_level, logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for name in ("app", "app.http", "app.agent", "app.agent.steps"):
        logging.getLogger(name).disabled = False

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            if handler.formatter is None:
                handler.setFormatter(JsonLogFormatter())


def log_agent_step(
    *,
    request_id: str,
    session_id: str,
    step: int,
    tool: str | None,
    duration_ms: int,
    event: str,
    status: str,
    tokens: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    """Emit a structured JSON log record for an agent step or tool execution."""
    payload: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": event,
        "request_id": request_id,
        "session_id": session_id,
        "step": step,
        "tool": tool,
        "status": status,
        "duration_ms": duration_ms,
        "tokens": tokens,
    }
    if extra:
        payload.update(extra)
    step_logger.info(redact_secrets(json.dumps(payload, default=str, separators=(",", ":"))))


def log_http_request(
    *,
    request_id: str,
    method: str,
    path: str,
    status_code: int,
    duration_ms: int,
) -> None:
    """Emit a structured JSON log record for an HTTP request."""
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": "http_request",
        "request_id": request_id,
        "method": method,
        "path": path,
        "status_code": status_code,
        "duration_ms": duration_ms,
    }
    http_logger.info(json.dumps(payload, separators=(",", ":")))
