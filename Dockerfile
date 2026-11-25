# Stage 1: Build PWA frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Slim Python 3.12 runtime for Render Free (512 MB RAM / 0.1 vCPU)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    YTCLEAN_CLOUD_MODE=1 \
    PORT=8765 \
    PATH="/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    nodejs \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv + official google-colab-cli with file-backed keyring for headless Linux containers
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && /root/.local/bin/uv tool install --with keyrings.alt google-colab-cli

WORKDIR /app

COPY requirements-cloud.txt ./
RUN /root/.local/bin/uv pip install --system --no-cache -r requirements-cloud.txt

COPY backend ./backend
COPY scripts/entrypoint-cloud.sh ./scripts/entrypoint-cloud.sh
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN chmod +x /app/scripts/entrypoint-cloud.sh

EXPOSE 8765
ENTRYPOINT ["/app/scripts/entrypoint-cloud.sh"]
