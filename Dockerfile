# Image de base legere avec Python 3.11
FROM python:3.11-slim

# ffmpeg est necessaire au decodage des fichiers .mp3 par pydub
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

EXPOSE 8000 7860

# Par defaut, lance l'API. Surcharger la commande pour lancer Gradio :
#   docker run <image> python app_gradio.py
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
