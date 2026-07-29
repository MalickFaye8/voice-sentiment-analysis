"""Tests unitaires du module de pretraitement audio.

Ces tests n'ont pas besoin des modeles Hugging Face : ils verifient uniquement
la logique de chargement/conversion/normalisation sur les fichiers de
demonstration fournis dans data/samples/.
"""

from pathlib import Path

import numpy as np
import pytest

from voice_sentiment.audio.preprocessing import load_and_preprocess
from voice_sentiment.config import SAMPLE_RATE

SAMPLES_DIR = Path(__file__).parent.parent / "data" / "samples"


@pytest.mark.parametrize("filename", ["positif.wav", "negatif.wav", "neutre.wav"])
def test_load_and_preprocess_returns_expected_format(filename: str) -> None:
    audio_path = SAMPLES_DIR / filename
    assert audio_path.exists(), f"Fichier de test manquant : {audio_path}"

    result = load_and_preprocess(audio_path)

    assert result.sample_rate == SAMPLE_RATE
    assert result.waveform.ndim == 1, "Le signal doit etre mono (1 dimension)"
    assert result.duration_s > 0
    assert np.max(np.abs(result.waveform)) <= 1.0 + 1e-6, "L'amplitude doit etre normalisee dans [-1, 1]"


def test_load_and_preprocess_rejects_unknown_extension(tmp_path) -> None:
    fake_file = tmp_path / "audio.ogg"
    fake_file.write_bytes(b"not a real ogg file")

    with pytest.raises(ValueError):
        load_and_preprocess(fake_file)
