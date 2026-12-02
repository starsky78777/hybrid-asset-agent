FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY config/ ./config/
COPY src/ ./src/

RUN useradd -m -u 10001 trader && mkdir -p /app/data && chown -R trader:trader /app
USER trader

CMD ["python", "-m", "src.main"]
