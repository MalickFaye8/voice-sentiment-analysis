"""Interface Gradio permettant de tester le pipeline complet (audio -> sentiment).

Affiche la transcription intermediaire (exige par l'enonce) ainsi que le
sentiment predit avec ses probabilites par classe.

Lancement local : python app_gradio.py (interface disponible sur http://localhost:7860)
"""

import logging
from pathlib import Path

import gradio as gr

from voice_sentiment.exceptions import AudioProcessingError
from voice_sentiment.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SAMPLES_DIR = Path(__file__).parent / "data" / "samples"


def analyze_audio(audio_file_path: str | None):
    """Callback Gradio : execute le pipeline et formate le resultat pour l'UI."""
    if audio_file_path is None:
        raise gr.Error("Veuillez fournir un fichier audio (upload ou microphone).")

    try:
        result = run_pipeline(audio_file_path)
    except AudioProcessingError as exc:
        # Message utilisateur clair, sans crash de l'application (exige par l'enonce).
        raise gr.Error(f"{type(exc).__name__} : {exc}") from exc
    except Exception as exc:
        logger.exception("Erreur inattendue dans le pipeline Gradio")
        raise gr.Error(f"Erreur interne inattendue : {exc}") from exc

    info = f"Confiance : {result.confidence:.0%}  |  Temps de traitement : {result.processing_time_ms:.0f} ms"
    return result.transcription, result.probabilities, info


with gr.Blocks(title="Detection de Sentiment dans des Appels Vocaux") as demo:
    gr.Markdown(
        "# Detection Automatique de Sentiment dans des Appels Vocaux\n"
        "Pipeline **Wav2Vec 2.0** (transcription) + **CamemBERT** (sentiment). "
        "Deposez un fichier audio (.wav/.mp3, 5 minutes max) ou utilisez le microphone."
    )

    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Fichier audio de l'appel",
            )
            analyze_btn = gr.Button("Analyser", variant="primary")

            example_files = sorted(SAMPLES_DIR.glob("*.wav")) if SAMPLES_DIR.exists() else []
            if example_files:
                gr.Examples(
                    examples=[[str(f)] for f in example_files],
                    inputs=audio_input,
                    label="Exemples (un par classe de sentiment)",
                )

        with gr.Column():
            transcription_output = gr.Textbox(label="Transcription (sortie du modele ASR)", lines=4)
            sentiment_output = gr.Label(label="Sentiment predit (probabilites par classe)", num_top_classes=3)
            info_output = gr.Markdown()

    analyze_btn.click(
        fn=analyze_audio,
        inputs=audio_input,
        outputs=[transcription_output, sentiment_output, info_output],
    )

if __name__ == "__main__":
    demo.launch()
