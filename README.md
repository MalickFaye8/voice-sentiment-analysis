# Détection Automatique de Sentiment dans des Appels Vocaux

Pipeline **ASR → NLP** qui transcrit un appel vocal client (`.wav`/`.mp3`) avec **Wav2Vec 2.0**, puis analyse le sentiment de la transcription (**positif / négatif / neutre**) avec un modèle de type **BERT (CamemBERT)**, accompagné d'un score de confiance.

> Projet d'examen — Module Deep Learning 2 — DIT (Dakar Institute of Technology)

---

## Sommaire

- [Architecture](#architecture)
- [Modèles utilisés et justification](#modèles-utilisés-et-justification)
- [Installation](#installation)
- [Reproduction / Lancement](#reproduction--lancement)
- [Utilisation de l'API](#utilisation-de-lapi)
- [Utilisation de l'interface Gradio](#utilisation-de-linterface-gradio)
- [Fichiers de démonstration](#fichiers-de-démonstration)
- [Tests](#tests)
- [Évaluation quantitative (bonus)](#évaluation-quantitative-bonus)
- [Conteneurisation Docker (bonus)](#conteneurisation-docker-bonus)
- [Gestion des erreurs](#gestion-des-erreurs)
- [Cas d'usage](#cas-dusage)
- [Limites connues](#limites-connues)
- [Structure du dépôt](#structure-du-dépôt)

---

## Architecture

```
Audio (.wav / .mp3, ≤ 5 min)
        │
        ▼
Prétraitement (mono, 16 kHz, amplitude normalisée)
        │
        ▼
ASR — Wav2Vec 2.0 (jonatasgrosman/wav2vec2-large-xlsr-53-french)
        │
        ▼
Transcription texte
        │
        ▼
Sentiment — CamemBERT (cardiffnlp/camembert-base-tweet-sentiment-fr)
        │
        ▼
Résultat : { transcription, sentiment, confidence, probabilities }
        │
        ├──► API REST (FastAPI — POST /predict)
        └──► Interface Gradio (upload/micro → transcription + sentiment)
```

Le cœur du pipeline (`src/voice_sentiment/pipeline.py`) est **partagé** entre l'API et l'interface Gradio : une seule implémentation, deux points d'entrée. Voir `Architecture_Projet_Sentiment_Vocal.docx` (à la racine du dépôt parent) pour le détail complet de la conception.

---

## Modèles utilisés et justification

| Tâche | Modèle | Lien Hugging Face | Justification |
|---|---|---|---|
| ASR | `jonatasgrosman/wav2vec2-large-xlsr-53-french` | https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-french | Wav2Vec 2.0 (XLSR-53) **spécifiquement fine-tuné pour le français** sur Common Voice (WER ≈ 17.6 % / CER ≈ 4.9 % sur le test set officiel) ; modèle explicitement suggéré par l'énoncé du projet et très largement utilisé/documenté sur le Hub. |
| Sentiment | `cardiffnlp/camembert-base-tweet-sentiment-fr` | https://huggingface.co/cardiffnlp/camembert-base-tweet-sentiment-fr | **CamemBERT** (variante de BERT pour le français, conforme à l'énoncé) fine-tuné sur `tweet_sentiment_multilingual` (français). Contrairement à d'autres modèles de sentiment français à échelle 1-5 étoiles, celui-ci expose **nativement 3 classes** (`negative` / `neutral` / `positive`), ce qui évite tout remapping approximatif et colle exactement à la classification en 3 classes demandée. |

Le mapping des labels bruts du modèle vers le français (`positive → positif`, etc.) est centralisé dans `src/voice_sentiment/config.py` (`SENTIMENT_LABEL_MAP`).

---

## Installation

### Prérequis

- Python ≥ 3.9 (développé et testé avec Python 3.12)
- [ffmpeg](https://ffmpeg.org/download.html) installé et accessible dans le `PATH` (nécessaire pour décoder les fichiers `.mp3`)
- ~3 Go d'espace disque libre pour le téléchargement des modèles (mis en cache par Hugging Face au premier lancement)

### Étapes

```bash
git clone <url-du-depot>
cd voice-sentiment-analysis

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .                 # installe le package voice_sentiment en mode editable
```

---

## Reproduction / Lancement

### Lancer l'API REST

```bash
uvicorn api.main:app --reload --port 8000
```

- Documentation interactive (Swagger) : http://localhost:8000/docs
- Healthcheck : http://localhost:8000/health

Au premier lancement, les deux modèles (~2 Go au total) sont téléchargés et mis en cache localement (`~/.cache/huggingface`).

### Lancer l'interface Gradio

```bash
python app_gradio.py
```

Interface disponible sur http://localhost:7860, avec 3 exemples pré-chargés (un par classe de sentiment).

---

## Utilisation de l'API

### Endpoint `POST /predict`

Reçoit un fichier audio (`multipart/form-data`) et retourne un JSON avec la transcription, le sentiment et le score de confiance.

**Exemple curl :**

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -F "file=@data/samples/positif.wav;type=audio/wav"
```

**Exemple de réponse :**

```json
{
  "filename": "positif.wav",
  "transcription": "je suis vraiment tres satisfait du service client...",
  "sentiment": "positif",
  "confidence": 0.94,
  "probabilities": {"positif": 0.94, "negatif": 0.02, "neutre": 0.04},
  "processing_time_ms": 812.4
}
```

**Exemple Python :** voir [`scripts/example_request.py`](scripts/example_request.py)

```bash
python scripts/example_request.py data/samples/negatif.wav
```

### Endpoint `GET /health`

Retourne l'état de santé de l'API et les noms des modèles chargés.

---

## Utilisation de l'interface Gradio

1. Déposer un fichier audio (`.wav`/`.mp3`, 5 minutes max) ou enregistrer directement au micro.
2. Cliquer sur **Analyser**.
3. L'interface affiche :
   - la **transcription intermédiaire** produite par Wav2Vec 2.0 ;
   - le **sentiment prédit** avec les probabilités des 3 classes ;
   - le score de confiance et le temps de traitement.

Des **exemples pré-chargés** (un par classe) sont disponibles directement dans l'interface.

---

## Fichiers de démonstration

Le dossier [`data/samples/`](data/samples/) contient 3 fichiers audio `.wav` (mono, 16 kHz), un par classe de sentiment :

| Fichier | Classe attendue | Phrase (synthétisée par TTS) |
|---|---|---|
| `positif.wav` | Positif | *« Je suis vraiment très satisfait du service client... »* |
| `negatif.wav` | Négatif | *« Je suis extrêmement mécontent, j'attends une réponse depuis trois semaines... »* |
| `neutre.wav` | Neutre | *« Je souhaite connaître les horaires d'ouverture de l'agence... »* |

En l'absence d'enregistrements réels d'appels clients, ces fichiers ont été générés par synthèse vocale (Google TTS, voix française) à partir de phrases types, via le script reproductible [`scripts/generate_sample_audio.py`](scripts/generate_sample_audio.py) :

```bash
python scripts/generate_sample_audio.py
```

---

## Tests

Les tests sont séparés en deux catégories :

- **Tests unitaires rapides** (pas de téléchargement de modèle) : logique de prétraitement et de validation.
- **Tests d'intégration** (marqués `@pytest.mark.integration`) : chargent réellement les modèles Hugging Face et exécutent le pipeline / l'API de bout en bout (plus lents, ~1-2 min au premier lancement).

```bash
# Tests rapides uniquement
pytest -m "not integration"

# Tous les tests, y compris l'intégration bout en bout
pytest
```

---

## Évaluation quantitative (bonus)

Un petit jeu de données annoté ([`evaluation/eval_data/annotations.csv`](evaluation/eval_data/annotations.csv)) permet de mesurer :

- **WER (Word Error Rate)** de l'ASR :
  ```bash
  python evaluation/evaluate_asr.py
  ```
- **Accuracy / F1-score** du sentiment (pipeline complet audio → sentiment) :
  ```bash
  python evaluation/evaluate_sentiment.py
  ```

### Résultats mesurés (sur les 3 fichiers de démonstration)

| Métrique | Résultat |
|---|---|
| WER global (ASR) | 21.05 % (17.65 % rapporté par les auteurs du modèle sur Common Voice FR) |
| Accuracy (sentiment, pipeline complet) | 66.7 % (2/3) |

Sur cet échantillon minimal, `neutre.wav` est mal classé **positif** (62 %) au lieu de neutre — la phrase ne contient aucun marqueur de sentiment explicite (demande d'horaires factuelle), ce que le modèle de sentiment (entraîné sur des tweets) interprète mal. C'est une illustration concrète de la limite documentée plus haut : le modèle généraliste peine sur des phrases neutres factuelles sans vocabulaire affectif. Un jeu d'évaluation plus large serait nécessaire pour une mesure statistiquement fiable ; celui fourni ici illustre la méthodologie reproductible.

---

## Conteneurisation Docker (bonus)

```bash
# Construire et lancer l'API + l'interface Gradio
docker compose up --build

# Ou individuellement :
docker build -t voice-sentiment .
docker run -p 8000:8000 voice-sentiment                       # API
docker run -p 7860:7860 voice-sentiment python app_gradio.py  # Gradio
```

L'image installe `ffmpeg` (nécessaire pour le décodage `.mp3`) et toutes les dépendances Python.

---

## Gestion des erreurs

Le pipeline gère explicitement les cas suivants (exigés par l'énoncé), via une hiérarchie d'exceptions custom (`src/voice_sentiment/exceptions.py`) :

| Cas | Exception | Code HTTP (API) |
|---|---|---|
| Extension non supportée (ni `.wav` ni `.mp3`) | `UnsupportedFormatError` | 400 |
| Fichier vide ou introuvable | `EmptyAudioError` | 400 |
| Audio silencieux (pas de signal vocal détectable) | `SilentAudioError` | 422 |
| Durée > 5 minutes | `AudioTooLongError` | 400 |
| Erreur interne inattendue | — | 500 |

Côté Gradio, ces exceptions sont interceptées et affichées comme un message d'erreur clair, sans interrompre l'application.

---

## Cas d'usage

- **Centres d'appels** : classification automatique et à grande échelle de la satisfaction client sur des heures d'enregistrements, sans écoute manuelle systématique.
- **Priorisation du support client** : détection automatique des appels à sentiment négatif pour les faire remonter en priorité à un superviseur.
- **Suivi qualité** : constitution d'indicateurs agrégés de satisfaction client dans le temps.
- **Intégration** : le endpoint `POST /predict` peut être appelé depuis n'importe quel système tiers (CRM, outil de ticketing) via une simple requête HTTP.

---

## Limites connues

- La qualité de l'analyse de sentiment **dépend directement** de la qualité de la transcription ASR : toute erreur de transcription se propage en aval.
- Le modèle ASR est optimisé pour le **français** ; les appels dans d'autres langues, très bruités, ou avec de forts accents régionaux auront une transcription dégradée.
- Le modèle de sentiment est un modèle **générique** (fine-tuné sur des tweets), non spécifiquement entraîné sur du vocabulaire de centre d'appel ; le sarcasme ou le jargon métier peuvent être mal interprétés.
- L'analyse porte uniquement sur le **texte transcrit** : la prosodie/tonalité vocale (ex. ironie perceptible à l'oral) n'est pas prise en compte.
- Durée de traitement limitée à **5 minutes par fichier**, conformément à l'énoncé.
- Aucun entraînement de modèle depuis zéro n'a été réalisé : usage exclusif de modèles pré-entraînés/fine-tunés, conformément aux consignes du projet.
- Les fichiers de démonstration sont des voix **synthétiques (TTS)**, en l'absence d'enregistrements réels d'appels clients ; les performances sur de la voix humaine réelle (bruit de fond, recouvrements de parole) peuvent différer.

---

## Structure du dépôt

```
voice-sentiment-analysis/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── src/voice_sentiment/
│   ├── config.py            # constantes (modèles, seuils, sample rate)
│   ├── exceptions.py        # hiérarchie d'exceptions custom
│   ├── schemas.py           # modèles Pydantic (requêtes/réponses)
│   ├── pipeline.py          # orchestrateur (point d'entrée unique)
│   ├── audio/                # prétraitement + validation
│   ├── asr/                  # wrapper Wav2Vec 2.0
│   └── sentiment/            # wrapper CamemBERT
├── api/main.py               # API FastAPI
├── app_gradio.py             # interface Gradio
├── data/samples/             # 3 fichiers audio de démo (1 par classe)
├── evaluation/                # scripts WER / accuracy / F1 (bonus)
├── scripts/                   # exemples d'appel API + génération audio démo
└── tests/                     # tests unitaires + intégration (pytest)
```

---

## Intégrité académique

Projet réalisé individuellement dans le cadre du module Deep Learning 2. Modèles pré-entraînés utilisés conformément aux consignes (aucun entraînement from scratch). Chaque partie du code est documentée et peut être expliquée en soutenance.
