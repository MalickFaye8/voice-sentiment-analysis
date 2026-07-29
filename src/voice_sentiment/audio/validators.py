"""Validation des fichiers audio en entree du pipeline.

Deux niveaux de controle :
1. validate_file(file_path) - avant tout chargement : extension, taille du fichier.
2. validate_preprocessed_audio(preprocessed) - apres chargement : duree, silence.

Chaque cas invalide leve une exception dediee (voir exceptions.py), interceptee
proprement par l'API (HTTP 400/422) et par l'interface Gradio (message clair).
"""

from pathlib import Path

import numpy as np

from voice_sentiment.audio.preprocessing import PreprocessedAudio
from voice_sentiment.config import ALLOWED_EXTENSIONS, MAX_AUDIO_DURATION_S, SILENCE_RMS_THRESHOLD
from voice_sentiment.exceptions import (
    AudioTooLongError,
    EmptyAudioError,
    SilentAudioError,
    UnsupportedFormatError,
)


def validate_file(file_path: str | Path) -> None:
    """Verifie l'extension et que le fichier n'est pas vide, avant tout chargement audio."""
    file_path = Path(file_path)

    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Format '{file_path.suffix}' non supporte. Formats acceptes : "
            f"{', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    if not file_path.exists() or file_path.stat().st_size == 0:
        raise EmptyAudioError("Le fichier audio est vide ou introuvable.")


def validate_preprocessed_audio(preprocessed: PreprocessedAudio) -> None:
    """Verifie la duree et l'absence de silence sur un signal deja pretraite."""
    if len(preprocessed.waveform) == 0:
        raise EmptyAudioError("Le fichier audio ne contient aucun echantillon exploitable.")

    if preprocessed.duration_s > MAX_AUDIO_DURATION_S:
        raise AudioTooLongError(
            f"Duree audio ({preprocessed.duration_s:.1f}s) superieure a la limite autorisee "
            f"({MAX_AUDIO_DURATION_S:.0f}s)."
        )

    rms = float(np.sqrt(np.mean(np.square(preprocessed.waveform))))
    if rms < SILENCE_RMS_THRESHOLD:
        raise SilentAudioError(
            "L'audio semble silencieux (aucun signal vocal detecte). "
            "Veuillez fournir un enregistrement contenant de la parole."
        )
