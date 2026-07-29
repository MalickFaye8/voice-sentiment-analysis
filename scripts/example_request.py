"""Exemple d'appel Python a l'API POST /predict.

Prerequis : l'API doit etre lancee (uvicorn api.main:app --port 8000).

Usage :
    python scripts/example_request.py [chemin_du_fichier_audio]
"""

import sys
from pathlib import Path

import requests

API_URL = "http://localhost:8000/predict"
DEFAULT_AUDIO = Path(__file__).parent.parent / "data" / "samples" / "positif.wav"


def main() -> None:
    audio_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_AUDIO

    if not audio_path.exists():
        print(f"Fichier introuvable : {audio_path}")
        sys.exit(1)

    with open(audio_path, "rb") as f:
        files = {"file": (audio_path.name, f, "audio/wav")}
        response = requests.post(API_URL, files=files, timeout=120)

    print(f"Status : {response.status_code}")
    print(response.json())


if __name__ == "__main__":
    main()
