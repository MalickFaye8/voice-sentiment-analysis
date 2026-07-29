"""API REST (FastAPI) exposant le pipeline de detection de sentiment vocal.

Endpoints :
- POST /predict : recoit un fichier audio (.wav/.mp3), retourne la transcription,
  le sentiment et le score de confiance au format JSON.
- GET /health    : indique si les modeles sont bien charges (utile pour un
  healthcheck Docker/monitoring).
- GET /          : informations de base sur l'API.

Lancement local : uvicorn api.main:app --reload --port 8000
Documentation Swagger auto-generee : http://localhost:8000/docs
"""

import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from voice_sentiment.asr.transcriber import get_transcriber
from voice_sentiment.config import ASR_MODEL_NAME, DEVICE, SENTIMENT_MODEL_NAME
from voice_sentiment.exceptions import (
    AudioProcessingError,
    AudioTooLongError,
    EmptyAudioError,
    SilentAudioError,
    UnsupportedFormatError,
)
from voice_sentiment.pipeline import run_pipeline
from voice_sentiment.schemas import ErrorResponse, HealthResponse, PredictResponse
from voice_sentiment.sentiment.classifier import get_classifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mapping des exceptions metier vers les codes HTTP appropries (cf. enonce :
# "le pipeline doit gerer proprement les fichiers invalides").
_ERROR_STATUS_CODES = {
    UnsupportedFormatError: 400,
    EmptyAudioError: 400,
    AudioTooLongError: 400,
    SilentAudioError: 422,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement des modeles au demarrage du serveur (une seule fois), plutot
    # qu'a chaque requete, pour la performance.
    logger.info("Prechargement des modeles ASR et sentiment...")
    get_transcriber()
    get_classifier()
    logger.info("Modeles prets. API operationnelle.")
    yield


app = FastAPI(
    title="API de Detection de Sentiment dans des Appels Vocaux",
    description="Pipeline ASR (Wav2Vec 2.0) + Analyse de sentiment (CamemBERT) pour appels clients.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["Info"])
def root() -> dict:
    return {
        "message": "API de detection de sentiment vocal. Voir /docs pour la documentation interactive.",
        "predict_endpoint": "/predict",
        "health_endpoint": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        asr_model=ASR_MODEL_NAME,
        sentiment_model=SENTIMENT_MODEL_NAME,
        device=DEVICE,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    tags=["Prediction"],
)
async def predict(file: UploadFile = File(..., description="Fichier audio .wav ou .mp3, 5 minutes max")):
    """Transcrit l'audio puis analyse le sentiment de la transcription."""
    suffix = Path(file.filename or "").suffix.lower()

    # Le fichier uploade est ecrit dans un fichier temporaire car les
    # librairies audio (soundfile/pydub) operent sur des chemins disque.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = run_pipeline(tmp_path)
        result.filename = file.filename or result.filename
        return result
    except AudioProcessingError as exc:
        status_code = _ERROR_STATUS_CODES.get(type(exc), 400)
        raise HTTPException(
            status_code=status_code,
            detail={"error": type(exc).__name__, "detail": str(exc)},
        ) from exc
    except Exception as exc:  # garde-fou : erreur interne inattendue (ex. OOM modele)
        logger.exception("Erreur interne lors du traitement de %s", file.filename)
        raise HTTPException(
            status_code=500,
            detail={"error": "InternalServerError", "detail": "Erreur interne lors du traitement de l'audio."},
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    # Uniformise le corps de reponse d'erreur au format ErrorResponse.
    detail = exc.detail if isinstance(exc.detail, dict) else {"error": "Error", "detail": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=detail)
