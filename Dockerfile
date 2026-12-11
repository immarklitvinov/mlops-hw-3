FROM python:3.12.16-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/srv/src:/srv \
    PYTHONUNBUFFERED=1

WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --group dev

# Embedding model is not baked in: `make model` downloads it once into ./models,
# docker-compose mounts it read-only at /opt/models.
ENV MODELS_DIR=/opt/models

COPY . .

ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA

RUN useradd --uid 10001 --create-home nimbus
USER nimbus
