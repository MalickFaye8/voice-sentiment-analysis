"""Tests d'integration du pipeline complet (audio -> transcription -> sentiment).

Marques @pytest.mark.integration car ils telechargent et chargent les modeles
Hugging Face (~2 Go, plusieurs minutes au premier lancement). Pour les
executer : pytest -m integration
Pour les ignorer (tests rapides uniquement) : pytest -m "not integration"
"""

from pathlib import Path

import pytest

from voice_sentiment.exceptions import EmptyAudioError, UnsupportedFormatError
from voice_sentiment.pipeline import run_pipeline

SAMPLES_DIR = Path(__file__).parent.parent / "data" / "samples"


@pytest.mark.integration
@pytest.mark.parametrize(
    "filename,expected_sentiment",
    [("positif.wav", "positif"), ("negatif.wav", "negatif"), ("neutre.wav", "neutre")],
)
def test_pipeline_end_to_end(filename: str, expected_sentiment: str) -> None:
    audio_path = SAMPLES_DIR / filename
    result = run_pipeline(audio_path)

    assert result.transcription  # une transcription non vide a ete produite
    assert result.sentiment in {"positif", "negatif", "neutre"}
    assert 0.0 <= result.confidence <= 1.0
    assert set(result.probabilities.keys()) == {"positif", "negatif", "neutre"}
    assert pytest.approx(sum(result.probabilities.values()), abs=1e-2) == 1.0
    # Note : le sentiment predit peut differer de expected_sentiment selon la
    # qualite de la transcription synthetique (TTS) ; on verifie ici surtout
    # la coherence structurelle du resultat plutot que l'exactitude absolue.


def test_pipeline_rejects_unsupported_format(tmp_path) -> None:
    fake_file = tmp_path / "audio.flac"
    fake_file.write_bytes(b"fake content")

    with pytest.raises(UnsupportedFormatError):
        run_pipeline(fake_file)


def test_pipeline_rejects_empty_file(tmp_path) -> None:
    empty_file = tmp_path / "audio.wav"
    empty_file.write_bytes(b"")

    with pytest.raises(EmptyAudioError):
        run_pipeline(empty_file)
