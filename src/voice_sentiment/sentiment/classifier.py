"""Analyse de sentiment (NLP) basee sur un modele de type BERT (CamemBERT).

Modele retenu : cardiffnlp/camembert-base-tweet-sentiment-fr, un CamemBERT
fine-tune nativement sur 3 classes (negative/neutral/positive), ce qui evite
tout remapping approximatif depuis une echelle a 5 etoiles. Les labels bruts
du modele sont traduits vers positif/negatif/neutre via SENTIMENT_LABEL_MAP.
"""

import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from voice_sentiment.config import DEVICE, SENTIMENT_LABEL_MAP, SENTIMENT_MODEL_NAME

logger = logging.getLogger(__name__)


class SentimentClassifier:
    """Encapsule le tokenizer et le modele de classification de sentiment."""

    def __init__(self, model_name: str = SENTIMENT_MODEL_NAME, device: str = DEVICE) -> None:
        logger.info("Chargement du modele de sentiment '%s' sur %s...", model_name, device)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()
        self.id2label = self.model.config.id2label
        logger.info("Modele de sentiment charge. Labels : %s", self.id2label)

    @torch.inference_mode()
    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        """Predit le sentiment d'un texte.

        Returns:
            Un triplet (label_francais, score_de_confiance, probabilites_par_classe).
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(
            self.device
        )
        logits = self.model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)

        probabilities_fr = {
            SENTIMENT_LABEL_MAP.get(self.id2label[i], self.id2label[i]): round(float(p), 4)
            for i, p in enumerate(probs)
        }

        best_idx = int(torch.argmax(probs).item())
        best_label_raw = self.id2label[best_idx]
        best_label_fr = SENTIMENT_LABEL_MAP.get(best_label_raw, best_label_raw)
        confidence = round(float(probs[best_idx]), 4)

        return best_label_fr, confidence, probabilities_fr


_classifier_instance: SentimentClassifier | None = None


def get_classifier() -> SentimentClassifier:
    """Retourne l'instance unique (singleton) du classifieur, en la creant si besoin."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = SentimentClassifier()
    return _classifier_instance
