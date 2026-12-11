FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml README.md requirements.txt /app/
COPY config /app/config
COPY src /app/src
COPY tests /app/tests

EXPOSE 8080

CMD ["python3", "-m", "niobate_pull_bal", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/niobate_journal.sqlite3"]
