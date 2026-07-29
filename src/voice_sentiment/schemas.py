"""Schemas Pydantic definissant le contrat de donnees du pipeline et de l'API.

L'utilisation de Pydantic garantit une validation automatique et permet a
FastAPI de generer une documentation Swagger fidele (cf. /docs).
"""

from pydantic import BaseModel, Field


class PredictResponse(BaseModel):
    """Reponse renvoyee par le pipeline (et donc par POST /predict)."""

    filename: str = Field(..., description="Nom du fichier audio traite")
    transcription: str = Field(..., description="Transcription textuelle produite par le modele ASR")
    sentiment: str = Field(..., description="Classe de sentiment predite : positif, negatif ou neutre")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance de la classe predite")
    probabilities: dict[str, float] = Field(
        ..., description="Probabilite associee a chacune des 3 classes de sentiment"
    )
    processing_time_ms: float = Field(..., description="Temps total de traitement en millisecondes")

    model_config = {
        "json_schema_extra": {
            "example": {
                "filename": "appel_client_042.wav",
                "transcription": "Le service etait vraiment excellent, merci beaucoup.",
                "sentiment": "positif",
                "confidence": 0.94,
                "probabilities": {"positif": 0.94, "negatif": 0.02, "neutre": 0.04},
                "processing_time_ms": 812.4,
            }
        }
    }


class ErrorResponse(BaseModel):
    """Reponse JSON renvoyee en cas d'erreur (fichier invalide, etc.)."""

    error: str = Field(..., description="Type de l'erreur")
    detail: str = Field(..., description="Message explicatif destine a l'utilisateur")


class HealthResponse(BaseModel):
    """Reponse de l'endpoint GET /health."""

    status: str
    asr_model: str
    sentiment_model: str
    device: str
