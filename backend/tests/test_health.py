from fastapi.testclient import TestClient

from app.main import app


def test_health_reports_status_and_dependencies():
    with TestClient(app) as client:  # `with` runs the lifespan startup/shutdown
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert "llm_configured" in body
    assert set(body["dependencies"]) == {"postgres", "qdrant"}
    assert all(v in {"up", "down"} for v in body["dependencies"].values())
