FROM python:3.11-slim
LABEL authors="alwin.zawadzki"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV PROJECT_PATH=/app

# Dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git build-essential ffmpeg ca-certificates libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Installer uv (astral.sh)
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/root/uv" sh || true
ENV PATH="/root/uv:$PATH"

WORKDIR /app

# 1. Copier UNIQUEMENT le fichier des dépendances
COPY requirements.txt .

# 2. Installer les dépendances.
RUN uv pip install --no-cache-dir --system --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r requirements.txt
# 3. Copier TOUT LE RESTE du code
COPY . .

EXPOSE 5005

# Lancement de l'application
CMD ["python", "src/main.py"]