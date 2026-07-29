"""Orchestrateur du pipeline complet : audio -> validation -> pretraitement ->
transcription (ASR) -> analyse de sentiment (NLP) -> resultat structure.

Ce module est l'unique point d'entree utilise a la fois par l'API FastAPI
(api/main.py) et par l'interface Gradio (app_gradio.py), afin de garantir une
seule source de verite pour la logique metier.
"""

import logging
import time
from pathlib import Path

from voice_sentiment.asr.transcriber import get_transcriber
from voice_sentiment.audio.preprocessing import load_and_preprocess
from voice_sentiment.audio.validators import validate_file, validate_preprocessed_audio
from voice_sentiment.schemas import PredictResponse
from voice_sentiment.sentiment.classifier import get_classifier

logger = logging.getLogger(__name__)


def run_pipeline(file_path: str | Path) -> PredictResponse:
    """Execute le pipeline complet sur un fichier audio et retourne le resultat structure.

    Leve une AudioProcessingError (ou sous-classe) si le fichier est invalide ;
    a charge de l'appelant (API / Gradio) de capturer ces exceptions et de les
    traduire en reponse adaptee a son contexte.
    """
    start_time = time.perf_counter()
    file_path = Path(file_path)

    # 1. Validation du fichier brut (extension, non-vide)
    validate_file(file_path)

    # 2. Chargement + pretraitement (mono, 16 kHz, amplitude normalisee)
    preprocessed = load_and_preprocess(file_path)

    # 3. Validation du signal pretraite (duree, silence)
    validate_preprocessed_audio(preprocessed)

    # 4. Transcription ASR (Wav2Vec 2.0)
    transcriber = get_transcriber()
    transcription = transcriber.transcribe(preprocessed.waveform, preprocessed.sample_rate)
    logger.info("Transcription (%s) : %s", file_path.name, transcription)

    # 5. Analyse de sentiment (BERT / CamemBERT)
    classifier = get_classifier()
    sentiment, confidence, probabilities = classifier.predict(transcription)
    logger.info("Sentiment (%s) : %s (confiance=%.2f)", file_path.name, sentiment, confidence)

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return PredictResponse(
        filename=file_path.name,
        transcription=transcription,
        sentiment=sentiment,
        confidence=confidence,
        probabilities=probabilities,
        processing_time_ms=round(elapsed_ms, 1),
    )
