"""Tests unitaires de la validation des fichiers audio (cas d'erreur exiges
par l'enonce : format non supporte, fichier vide, audio silencieux, trop long).
"""

import numpy as np
import pytest

from voice_sentiment.audio.preprocessing import PreprocessedAudio
from voice_sentiment.audio.validators import validate_file, validate_preprocessed_audio
from voice_sentiment.config import MAX_AUDIO_DURATION_S, SAMPLE_RATE
from voice_sentiment.exceptions import (
    AudioTooLongError,
    EmptyAudioError,
    SilentAudioError,
    UnsupportedFormatError,
)


def test_validate_file_rejects_unsupported_extension(tmp_path) -> None:
    fake_file = tmp_path / "audio.flac"
    fake_file.write_bytes(b"fake content")

    with pytest.raises(UnsupportedFormatError):
        validate_file(fake_file)


def test_validate_file_rejects_empty_file(tmp_path) -> None:
    empty_file = tmp_path / "audio.wav"
    empty_file.write_bytes(b"")

    with pytest.raises(EmptyAudioError):
        validate_file(empty_file)


def test_validate_file_accepts_supported_extension(tmp_path) -> None:
    valid_file = tmp_path / "audio.wav"
    valid_file.write_bytes(b"fake but non-empty content")

    validate_file(valid_file)  # ne doit pas lever d'exception


def test_validate_preprocessed_audio_rejects_silence() -> None:
    silent_audio = PreprocessedAudio(
        waveform=np.zeros(SAMPLE_RATE * 2, dtype=np.float32),  # 2s de silence pur
        sample_rate=SAMPLE_RATE,
        duration_s=2.0,
    )

    with pytest.raises(SilentAudioError):
        validate_preprocessed_audio(silent_audio)


def test_validate_preprocessed_audio_rejects_too_long() -> None:
    too_long_audio = PreprocessedAudio(
        waveform=np.random.uniform(-0.5, 0.5, size=10).astype(np.float32),
        sample_rate=SAMPLE_RATE,
        duration_s=MAX_AUDIO_DURATION_S + 1,
    )

    with pytest.raises(AudioTooLongError):
        validate_preprocessed_audio(too_long_audio)


def test_validate_preprocessed_audio_accepts_valid_signal() -> None:
    valid_audio = PreprocessedAudio(
        waveform=np.random.uniform(-0.5, 0.5, size=SAMPLE_RATE).astype(np.float32),
        sample_rate=SAMPLE_RATE,
        duration_s=1.0,
    )

    validate_preprocessed_audio(valid_audio)  # ne doit pas lever d'exception
