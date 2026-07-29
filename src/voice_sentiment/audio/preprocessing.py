"""Chargement et pretraitement des fichiers audio.

Etapes demandees par l'enonce : conversion mono, reechantillonnage a 16 kHz,
normalisation de l'amplitude. Le resultat est un tableau numpy 1D float32,
directement consommable par le processor Wav2Vec2.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from pydub import AudioSegment

from voice_sentiment.config import SAMPLE_RATE


@dataclass
class PreprocessedAudio:
    waveform: np.ndarray  # mono, 16 kHz, float32, amplitude normalisee dans [-1, 1]
    sample_rate: int
    duration_s: float


def _load_wav(file_path: Path) -> tuple[np.ndarray, int]:
    """Charge un fichier .wav via soundfile (ne necessite pas ffmpeg)."""
    waveform, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    # soundfile retourne (samples, channels) -> on transpose en (channels, samples)
    return waveform.T, sr


def _load_mp3(file_path: Path) -> tuple[np.ndarray, int]:
    """Charge un fichier .mp3 via pydub (necessite le binaire ffmpeg sur le PATH)."""
    segment = AudioSegment.from_file(str(file_path), format="mp3")
    sr = segment.frame_rate
    channels = segment.channels
    samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
    # normalisation en fonction de la profondeur d'echantillonnage (ex. 16 bits -> 32768)
    max_value = float(1 << (8 * segment.sample_width - 1))
    samples = samples / max_value
    samples = samples.reshape((-1, channels)).T  # (channels, samples)
    return samples, sr


def _to_mono(waveform: np.ndarray) -> np.ndarray:
    """Convertit un signal multi-canal en mono par moyenne des canaux."""
    if waveform.shape[0] == 1:
        return waveform[0]
    return waveform.mean(axis=0)


def _resample(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Reechantillonne le signal a la frequence cible (interpolation lineaire simple)."""
    if orig_sr == target_sr:
        return waveform
    duration = len(waveform) / orig_sr
    n_target_samples = int(round(duration * target_sr))
    orig_indices = np.linspace(0, len(waveform) - 1, num=len(waveform))
    target_indices = np.linspace(0, len(waveform) - 1, num=n_target_samples)
    return np.interp(target_indices, orig_indices, waveform).astype(np.float32)


def _normalize_amplitude(waveform: np.ndarray) -> np.ndarray:
    """Normalisation d'amplitude (peak normalization) : ramene le signal dans [-1, 1]."""
    peak = np.max(np.abs(waveform))
    if peak == 0:
        return waveform
    return (waveform / peak).astype(np.float32)


def load_and_preprocess(file_path: str | Path) -> PreprocessedAudio:
    """Pipeline complet de pretraitement : charge, convertit en mono, reechantillonne
    a 16 kHz et normalise l'amplitude.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".wav":
        raw_waveform, orig_sr = _load_wav(file_path)
    elif suffix == ".mp3":
        raw_waveform, orig_sr = _load_mp3(file_path)
    else:
        # La validation du format est normalement deja faite en amont (validators.py),
        # ce garde-fou evite un comportement indefini si la fonction est appelee seule.
        raise ValueError(f"Extension audio non geree par le preprocessing : {suffix}")

    mono_waveform = _to_mono(raw_waveform)
    resampled_waveform = _resample(mono_waveform, orig_sr, SAMPLE_RATE)
    normalized_waveform = _normalize_amplitude(resampled_waveform)

    duration_s = len(normalized_waveform) / SAMPLE_RATE
    return PreprocessedAudio(waveform=normalized_waveform, sample_rate=SAMPLE_RATE, duration_s=duration_s)
