"""Hierarchie d'exceptions custom pour la gestion d'erreurs du pipeline.

Chaque exception correspond a un cas explicitement demande par l'enonce
(format non supporte, fichier vide, audio silencieux) et est mappee vers un
code HTTP dedie dans l'API (cf. api/main.py) et vers un message utilisateur
clair dans l'interface Gradio (cf. app_gradio.py).
"""


class AudioProcessingError(Exception):
    """Exception de base pour toute erreur liee au traitement d'un fichier audio."""


class UnsupportedFormatError(AudioProcessingError):
    """Leve quand l'extension du fichier n'est pas .wav ou .mp3."""


class EmptyAudioError(AudioProcessingError):
    """Leve quand le fichier est vide (0 octet) ou ne contient aucun echantillon."""


class SilentAudioError(AudioProcessingError):
    """Leve quand l'audio ne contient pas de signal exploitable (silence)."""


class AudioTooLongError(AudioProcessingError):
    """Leve quand la duree de l'audio depasse la limite autorisee (5 minutes)."""
