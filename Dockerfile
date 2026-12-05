# Order Intelligence API. Build:  docker build -t zomato-oi .   Run:  docker run -p 8000:8000 zomato-oi
FROM python:3.14.0-slim


ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1\
    PARTD_LLM=stub\
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1


WORKDIR /app


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app ./app
COPY guardrails ./guardrails
COPY mlops ./mlops
COPY models ./models
COPY data ./data
COPY prompts ./prompts


# run as a non-root user; the app writes its prediction log to /app/logs
#lock down code permissions to read-only
RUN useradd --create-home appuser \
    && mkdir -p /app/logs \
    && chown -R root:root /app \
    && chmod -R 555 /app \
    && chown -R appuser:appuser /app/logs \
    && chmod -R 755 /app/logs
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

  CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]