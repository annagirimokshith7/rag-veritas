FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN pip install --no-cache-dir .[kb]

RUN useradd -m veritas
USER veritas

EXPOSE 8501

HEALTHCHECK --interval=60s --timeout=10s --start-period=60s \
    CMD curl -sf http://localhost:8501 || exit 1

CMD ["python", "-m", "streamlit", "run", "/app/src/veritas/app.py", \
     "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
