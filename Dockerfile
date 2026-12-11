FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ORCHARD_DB_PATH=/app/data/orchard_fleet.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18494

CMD ["python3", "-m", "orchard_uav_sort.cli", "serve", "--host", "0.0.0.0", "--port", "18494"]
