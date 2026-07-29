"""Tests d'integration de l'API FastAPI.

Marques @pytest.mark.integration car le demarrage de l'app (lifespan) charge
les modeles Hugging Face. Pour les executer : pytest -m integration
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

SAMPLES_DIR = Path(__file__).parent.parent / "data" / "samples"


@pytest.mark.integration
def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"


@pytest.mark.integration
def test_predict_endpoint_with_valid_audio() -> None:
    with TestClient(app) as client:
        with open(SAMPLES_DIR / "positif.wav", "rb") as f:
            response = client.post("/predict", files={"file": ("positif.wav", f, "audio/wav")})

        assert response.status_code == 200
        body = response.json()
        assert body["sentiment"] in {"positif", "negatif", "neutre"}
        assert "transcription" in body
        assert "confidence" in body


@pytest.mark.integration
def test_predict_endpoint_rejects_unsupported_format() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict", files={"file": ("audio.flac", b"fake content", "audio/flac")}
        )
        assert response.status_code == 400
        assert response.json()["error"] == "UnsupportedFormatError"


@pytest.mark.integration
def test_predict_endpoint_rejects_empty_file() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", files={"file": ("audio.wav", b"", "audio/wav")})
        assert response.status_code == 400
        assert response.json()["error"] == "EmptyAudioError"
