# FinIntel AI API + UI. CPU-only image. Model weights are downloaded at build time so the
# container runs offline (no outbound calls at runtime except configured Azure endpoints).
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/opt/hf MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && grep -v '^torch==' requirements.txt > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
COPY finintel ./finintel
COPY data ./data
COPY artifacts ./artifacts
COPY prompts ./prompts
COPY config ./config
COPY docs ./docs
ENV HF_HUB_OFFLINE=1 FININTEL_ENV=container
RUN useradd -m appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "finintel.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
