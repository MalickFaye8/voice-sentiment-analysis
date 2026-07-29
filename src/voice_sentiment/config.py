"""Configuration centralisee du pipeline.

Toutes les constantes sont surchargeables via des variables d'environnement
(cf. .env.example) pour eviter de modifier le code lors d'un changement de
modele ou de seuil.
"""

import os

import torch

# --- Audio ---
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
MAX_AUDIO_DURATION_S = float(os.getenv("MAX_AUDIO_DURATION_S", "300"))  # 5 minutes (enonce)
ALLOWED_EXTENSIONS = {".wav", ".mp3"}
# En dessous de ce seuil de RMS (amplitude moyenne), l'audio est considere silencieux.
SILENCE_RMS_THRESHOLD = float(os.getenv("SILENCE_RMS_THRESHOLD", "0.001"))

# --- Modeles Hugging Face ---
# ASR : Wav2Vec 2.0 fine-tune pour le francais (suggere par l'enonce), WER ~17.6% sur Common Voice FR.
ASR_MODEL_NAME = os.getenv("ASR_MODEL_NAME", "jonatasgrosman/wav2vec2-large-xlsr-53-french")

# Sentiment : CamemBERT fine-tune sur des tweets francais, 3 classes natives
# (negative/neutral/positive) -> aucun remapping de labels necessaire.
SENTIMENT_MODEL_NAME = os.getenv(
    "SENTIMENT_MODEL_NAME", "cardiffnlp/camembert-base-tweet-sentiment-fr"
)

# Mapping des labels bruts du modele HF vers les libelles francais attendus par l'enonce.
SENTIMENT_LABEL_MAP = {
    "positive": "positif",
    "negative": "negatif",
    "neutral": "neutre",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Divers ---
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
