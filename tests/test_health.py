"""Tests for the /health endpoint."""

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError

from app.config import Settings
from app.db.session import get_db
from app.main import create_app


async def test_health_ok(client: AsyncClient) -> None:
    """GET /health returns 200 when database connectivity check succeeds."""
    response = await client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"
    assert payload["environment"] == "test"
    assert payload["version"] == "0.1.0"
    assert "timestamp" in payload


async def test_health_degraded_when_db_unavailable(test_settings: Settings) -> None:
    """GET /health returns 503 degraded status when the DB query fails."""

    class FailingSession:
        async def execute(self, *_args: object, **_kwargs: object) -> None:
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    app = create_app(test_settings)

    async def _failing_db() -> AsyncIterator[FailingSession]:
        yield FailingSession()

    app.dependency_overrides[get_db] = _failing_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        response = await async_client.get("/health")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "unavailable"


@pytest.mark.parametrize("method", ["POST", "DELETE"])
async def test_health_method_not_allowed(client: AsyncClient, method: str) -> None:
    """Non-GET methods on /health return 405 Method Not Allowed."""
    response = await client.request(method, "/health")
    assert response.status_code == 405
