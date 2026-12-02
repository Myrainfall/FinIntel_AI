# FinIntel AI API + UI. CPU-only image. Model weights are downloaded at build time so the
# container runs fully offline (no outbound calls at runtime).
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/opt/hf MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && grep -v '^torch==' requirements.txt > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt
COPY finintel/llm/revisions.py /tmp/revisions.py
RUN cd /tmp && python -c "from revisions import BGE, RERANKER, REV; from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer(BGE, revision=REV[BGE]); CrossEncoder(RERANKER, revision=REV[RERANKER])"
COPY finintel ./finintel
COPY data ./data
COPY artifacts ./artifacts
COPY prompts ./prompts
COPY config ./config
COPY docs ./docs
# The container listens on all interfaces, so it defaults to bearer-token auth (fails closed without a tokens file):
#   docker run -e FININTEL_TOKENS_FILE=/run/secrets/tokens.json -v $PWD/tokens.json:/run/secrets/tokens.json:ro ...
ENV HF_HUB_OFFLINE=1 FININTEL_ENV=container FININTEL_AUTH=token
RUN useradd -m appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "finintel.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
