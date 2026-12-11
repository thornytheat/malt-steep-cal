FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MALT_STEEP_DB=/data/malthouse_ledger.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests

RUN mkdir -p /data

EXPOSE 8080

CMD ["python3", "-m", "malt_steep_cal", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/data/malthouse_ledger.sqlite3"]
