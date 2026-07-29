"""Transcription vocale (ASR) basee sur Wav2Vec 2.0.

Le modele et le processor sont charges une seule fois (pattern singleton) via
get_transcriber(), afin d'eviter de re-telecharger/re-instancier le modele a
chaque requete API ou Gradio (couteux en temps et en memoire).
"""

import logging

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from voice_sentiment.config import ASR_MODEL_NAME, DEVICE

logger = logging.getLogger(__name__)


class Wav2VecTranscriber:
    """Encapsule le processor et le modele Wav2Vec2 pour la transcription francais."""

    def __init__(self, model_name: str = ASR_MODEL_NAME, device: str = DEVICE) -> None:
        logger.info("Chargement du modele ASR '%s' sur %s...", model_name, device)
        self.device = device
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
        self.model.eval()
        logger.info("Modele ASR charge.")

    @torch.inference_mode()
    def transcribe(self, waveform: np.ndarray, sample_rate: int) -> str:
        """Transcrit un signal audio mono en texte via decodage CTC greedy.

        Args:
            waveform: signal audio mono, float32, normalise dans [-1, 1].
            sample_rate: frequence d'echantillonnage du signal (doit etre 16000).
        """
        inputs = self.processor(
            waveform, sampling_rate=sample_rate, return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)

        logits = self.model(input_values).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]

        return transcription.strip().lower()


_transcriber_instance: Wav2VecTranscriber | None = None


def get_transcriber() -> Wav2VecTranscriber:
    """Retourne l'instance unique (singleton) du transcripteur, en la creant si besoin."""
    global _transcriber_instance
    if _transcriber_instance is None:
        _transcriber_instance = Wav2VecTranscriber()
    return _transcriber_instance
