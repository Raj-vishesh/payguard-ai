FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=7860

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY knowledge_base ./knowledge_base
COPY eval ./eval
COPY web ./web
COPY tests ./tests

# Pre-build synthetic SQLite DB, ML/PyTorch models & eval report for fast startup
RUN python -m payguard.pipeline

EXPOSE 7860

CMD ["sh", "-c", "uvicorn payguard.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
