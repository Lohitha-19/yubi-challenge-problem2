FROM python:3.12.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp

WORKDIR /app

# LightGBM requires OpenMP runtime (libgomp1) on slim Debian images
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/
COPY Makefile README.md pyproject.toml ./
RUN chmod -R a-x,+X src tests

CMD ["python", "-m", "src.cli", "run"]
