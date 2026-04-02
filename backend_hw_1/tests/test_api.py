from fastapi.testclient import TestClient
from app.main import app
from unittest.mock import patch

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_embed_returns_embedding():
    with TestClient(app) as client:
        response = client.post("/embed", json={"text": "Привет мир"})
        assert response.status_code == 200

        data = response.json()
        assert "embedding" in data
        assert isinstance(data["embedding"], list)
        assert "inference_time_ms" in data
        assert isinstance(data["inference_time_ms"], float)
        assert len(data["embedding"]) > 0
        assert isinstance(data["embedding"][0], float)


def test_embed_rejects_empty_text():
    with TestClient(app) as client:
        response = client.post("/embed", json={"text": ""})
        assert response.status_code == 422


def test_embed_rejects_blank_text():
    with TestClient(app) as client:
        response = client.post("/embed", json={"text": "   "})
        assert response.status_code == 422


def test_embed_requires_text_field():
    with TestClient(app) as client:
        response = client.post("/embed", json={})
        assert response.status_code == 422


def test_embed_returns_500_on_internal_error():
    with patch("app.main.model_service.get_embedding", side_effect=Exception("error")):
        with TestClient(app) as client:
            response = client.post("/embed", json={"text": "Привет мир"})
            assert response.status_code == 500
            assert response.json() == {"detail": "Internal server error"}