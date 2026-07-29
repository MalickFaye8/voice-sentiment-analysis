"""Evaluation quantitative de l'ASR (bonus +1 pt) : calcul du WER (Word Error
Rate) entre les transcriptions produites par le pipeline et des transcriptions
de reference, sur le petit jeu de donnees annote evaluation/eval_data/annotations.csv.

Usage : python evaluation/evaluate_asr.py
"""

import csv
import sys
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from voice_sentiment.audio.preprocessing import load_and_preprocess  # noqa: E402
from voice_sentiment.asr.transcriber import get_transcriber  # noqa: E402

ANNOTATIONS_PATH = Path(__file__).parent / "eval_data" / "annotations.csv"


def main() -> None:
    with open(ANNOTATIONS_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    transcriber = get_transcriber()

    references, hypotheses = [], []
    print(f"{'Fichier':<25} {'WER':>8}")
    print("-" * 35)

    for row in rows:
        audio_path = (ANNOTATIONS_PATH.parent / row["audio_file"]).resolve()
        preprocessed = load_and_preprocess(audio_path)
        hypothesis = transcriber.transcribe(preprocessed.waveform, preprocessed.sample_rate)
        reference = row["reference_transcription"]

        sample_wer = jiwer.wer(reference, hypothesis)
        references.append(reference)
        hypotheses.append(hypothesis)

        print(f"{audio_path.name:<25} {sample_wer:>8.2%}")

    global_wer = jiwer.wer(references, hypotheses)
    print("-" * 35)
    print(f"{'WER global':<25} {global_wer:>8.2%}")


if __name__ == "__main__":
    main()
