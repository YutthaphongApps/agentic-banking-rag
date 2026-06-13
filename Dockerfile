# syntax=docker/dockerfile:1
#
# Multi-stage build for the banking-rag FastAPI service.
#   Stage 1 (builder) : install dependencies into an isolated venv at /opt/venv
#   Stage 2 (runtime)  : python:3.13-slim + copied venv + app/, run as non-root
#
# Config is read from environment variables (pydantic-settings); the .env file
# is intentionally NOT baked into the image — supply secrets at run time via
# `--env-file`, `-e`, or a Kubernetes Secret.

# ---------------------------------------------------------------------------
# Stage 1: builder
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

# Fail fast, no .pyc, unbuffered logs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Isolated virtualenv we can copy wholesale into the runtime stage.
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /build

# Install dependencies first so this layer caches across app-code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2: runtime
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# Non-root user (banking security: never run the service as root).
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --no-create-home --home-dir /app appuser

WORKDIR /app

# Bring over the prebuilt venv from the builder stage.
COPY --from=builder /opt/venv /opt/venv

# Copy only the FastAPI application package (no src/, documents/, tests/, .env).
COPY --chown=appuser:appgroup app/ ./app/

USER appuser

EXPOSE 8000

# Liveness probe bound to GET /health (process-level; never touches Azure).
# Uses stdlib urllib so we don't have to install curl into the slim image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
