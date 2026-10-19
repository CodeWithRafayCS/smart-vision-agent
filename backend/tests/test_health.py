"""Unit and API contract tests for the Phase 1 /health endpoint."""

from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """Verify GET /health returns 200 OK and expected readiness schema."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "Smart Vision Agent API"
    assert "object_model_ready" in data
    assert data["allow_cloud_vision"] is False


def test_cors_allows_exact_vite_origin() -> None:
    """Verify CORS header echoes http://localhost:5173 and does not use wildcard."""
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_camera_status_endpoint() -> None:
    """Verify GET /camera/status returns recommended resolution and privacy flags."""
    response = client.get("/camera/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["recommended_width"] == 640
    assert data["mirror"] is True
    assert data["frames_stored"] is False

