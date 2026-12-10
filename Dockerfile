FROM docker.io/library/python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    NLTK_DATA=/app/.cache/nltk_data

WORKDIR /app

RUN addgroup --system app && adduser --system --ingroup app appuser \
    && mkdir -p /app/.cache/huggingface /app/.cache/nltk_data \
    && chown -R appuser:app /app

FROM base AS builder

COPY requirements-api.txt .
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements-api.txt \
    && /opt/venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && mkdir -p /opt/nltk_data && chmod 700 /opt/nltk_data \
    && /opt/venv/bin/python -c "import nltk; assert nltk.download('stopwords', download_dir='/opt/nltk_data', quiet=True, raise_on_error=True)" \
    && apt-get purge -y --auto-remove build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /root/.cache

FROM base AS ui-builder

COPY requirements.txt .
RUN python -m venv /opt/venv-ui \
    && /opt/venv-ui/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv-ui/bin/pip install --no-cache-dir -r requirements.txt \
    && rm -rf /tmp/* /root/.cache

FROM base AS dev

COPY --from=builder --chown=appuser:app /opt/venv /opt/venv
COPY --from=builder --chown=appuser:app /app/.cache/huggingface /app/.cache/huggingface
COPY --from=builder --chown=appuser:app /opt/nltk_data /app/.cache/nltk_data
ENV PATH="/opt/venv/bin:$PATH"

COPY --chown=appuser:app app ./app
COPY --chown=appuser:app corpus ./corpus
COPY --chown=appuser:app vector_store ./vector_store

USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

FROM base AS prod

COPY --from=builder --chown=appuser:app /opt/venv /opt/venv
COPY --from=builder --chown=appuser:app /app/.cache/huggingface /app/.cache/huggingface
COPY --from=builder --chown=appuser:app /opt/nltk_data /app/.cache/nltk_data
ENV PATH="/opt/venv/bin:$PATH" \
    APP_ENV=production \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY --chown=appuser:app app ./app
COPY --chown=appuser:app corpus ./corpus
COPY --chown=appuser:app vector_store ./vector_store

USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS ui

COPY --from=ui-builder --chown=appuser:app /opt/venv-ui /opt/venv-ui
ENV PATH="/opt/venv-ui/bin:$PATH"

COPY --chown=appuser:app streamlit_app.py .
COPY --chown=appuser:app .streamlit ./.streamlit

USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
