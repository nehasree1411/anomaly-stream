# Spark Structured Streaming job (PySpark in local mode) + scoring libraries
FROM python:3.11-slim-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app TZ=UTC
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt pyspark==3.5.3
COPY src ./src
CMD ["python", "-m", "src.streaming.job"]
