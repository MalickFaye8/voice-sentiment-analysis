"""Evaluation quantitative du sentiment (bonus +1 pt) : accuracy et F1-score
entre les sentiments predits par le pipeline complet (audio -> ASR -> sentiment)
et les sentiments de reference, sur evaluation/eval_data/annotations.csv.

Usage : python evaluation/evaluate_sentiment.py
"""

import csv
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from voice_sentiment.pipeline import run_pipeline  # noqa: E402

ANNOTATIONS_PATH = Path(__file__).parent / "eval_data" / "annotations.csv"


def main() -> None:
    with open(ANNOTATIONS_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    y_true, y_pred = [], []
    print(f"{'Fichier':<25} {'Attendu':<10} {'Predit':<10}")
    print("-" * 45)

    for row in rows:
        audio_path = (ANNOTATIONS_PATH.parent / row["audio_file"]).resolve()
        result = run_pipeline(audio_path)

        y_true.append(row["reference_sentiment"])
        y_pred.append(result.sentiment)

        print(f"{audio_path.name:<25} {row['reference_sentiment']:<10} {result.sentiment:<10}")

    print("-" * 45)
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.2%}\n")
    print(classification_report(y_true, y_pred, labels=["positif", "negatif", "neutre"], zero_division=0))


if __name__ == "__main__":
    main()
