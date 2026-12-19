FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ATIC_HOST=0.0.0.0 \
    PORT=8095 \
    ATIC_DB_PATH=/var/data/atic/central_ingestion.db

WORKDIR /app

RUN useradd --create-home --shell /bin/bash atic \
    && mkdir -p /var/data/atic \
    && chown -R atic:atic /var/data/atic

COPY pyproject.toml README.md run_atic_server.py ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[parquet,atic,atic-server]"

USER atic

EXPOSE 8095

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; p=os.environ.get('PORT','8095'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)"

CMD ["python", "run_atic_server.py"]
