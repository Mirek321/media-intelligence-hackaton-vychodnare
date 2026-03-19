# Example Dockerfile for a FastAPI application.
# Teams can modify this as needed, but should document any changes in the README.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /bin/uv

# --------- deps stage ----------
FROM base AS deps
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# --------- production stage ----------
FROM base AS production
COPY --from=deps /app/.venv /app/.venv
COPY . .
ENV PATH="/app/.venv/bin:$PATH"
ENV APP_ENV=production \
    APP_PORT=8000
# App entrypoint is src/api/__init__.py exposing "app"
EXPOSE 8000
CMD ["/bin/sh", "-c", "/app/.venv/bin/uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-${APP_PORT:-8000}}"]

# --------- development stage ----------
FROM base AS development
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
# CMD is set by docker-compose.dev.yaml
