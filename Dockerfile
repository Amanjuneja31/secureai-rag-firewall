FROM python:3.11-slim
WORKDIR /app
ARG SBERT_MODEL=sentence-transformers/all-MiniLM-L6-v2
COPY requirements.txt requirements-lite.txt ./
# the embedding model is baked into the image; build with --build-arg SBERT_MODEL=... if you change SBERT_MODEL at runtime
RUN pip install --no-cache-dir -r requirements.txt \
 && python -m spacy download en_core_web_sm \
 && python -c "import os; from sentence_transformers import SentenceTransformer as S; S(os.environ['SBERT_MODEL'])"
ENV SBERT_MODEL=$SBERT_MODEL
COPY . .
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/health')" || exit 1
CMD ["uvicorn", "secureai.api:app", "--host", "0.0.0.0", "--port", "8000"]
