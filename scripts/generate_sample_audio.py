"""Genere les 3 fichiers audio de demonstration exiges par l'enonce (un par
classe de sentiment), a partir de phrases francaises types synthetisees par
text-to-speech (gTTS), puis converties en .wav mono 16 kHz.

Ces fichiers sont fournis a titre de demonstration reproductible en l'absence
d'enregistrements reels d'appels clients. Ce script est documente dans le
README pour la transparence et la reproductibilite (cf. exigences de l'enonce).

Usage : python scripts/generate_sample_audio.py
"""

import logging
import subprocess
from pathlib import Path

import imageio_ffmpeg
from gtts import gTTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

SAMPLES_DIR = Path(__file__).parent.parent / "data" / "samples"

PHRASES = {
    "positif": (
        "Je suis vraiment tres satisfait du service client, l'agent a resolu "
        "mon probleme tres rapidement et avec beaucoup de gentillesse, merci beaucoup."
    ),
    "negatif": (
        "Je suis extremement mecontent, j'attends une reponse depuis trois semaines "
        "et personne ne me rappelle, c'est absolument inadmissible."
    ),
    "neutre": (
        "Je souhaite connaitre les horaires d'ouverture de l'agence ainsi que "
        "les documents necessaires pour ouvrir un compte."
    ),
}


def generate() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    for label, phrase in PHRASES.items():
        mp3_path = SAMPLES_DIR / f"{label}.mp3"
        wav_path = SAMPLES_DIR / f"{label}.wav"

        logger.info("Synthese TTS pour la classe '%s'...", label)
        tts = gTTS(text=phrase, lang="fr")
        tts.save(str(mp3_path))

        logger.info("Conversion en .wav mono 16 kHz...")
        # Appel direct au binaire ffmpeg (portable, fourni par imageio-ffmpeg) pour eviter
        # la dependance a ffprobe qu'utilise pydub pour sonder le fichier source.
        subprocess.run(
            [
                FFMPEG_EXE, "-y", "-i", str(mp3_path),
                "-ac", "1", "-ar", "16000",
                str(wav_path),
            ],
            check=True,
            capture_output=True,
        )

        mp3_path.unlink()  # on ne garde que le .wav final dans le depot
        logger.info("Fichier genere : %s", wav_path)

    logger.info("Termine. 3 fichiers audio generes dans %s", SAMPLES_DIR)


if __name__ == "__main__":
    generate()
