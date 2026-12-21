# syntax=docker/dockerfile:1.7

# ---- builder: Rust toolchain + uv, compiles huginn-core and resolves the venv ----
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# One optional dependency group to add, e.g. `--build-arg DEPENDENCY_GROUPS=background`
# for the mask latency budget (onnxruntime, onnx, onnxscript, coremltools). Empty: the
# main install only.
ARG DEPENDENCY_GROUPS=""

# Install third-party deps first so they cache independently of our sources.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace \
        ${DEPENDENCY_GROUPS:+--group ${DEPENDENCY_GROUPS}}

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/app/target \
    uv sync --frozen --no-dev --no-editable \
        ${DEPENDENCY_GROUPS:+--group ${DEPENDENCY_GROUPS}}

# ---- runtime: plain Python, venv copied over ----
FROM python:3.13-slim-bookworm

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app alembic.ini ./

# The image has no .git: reports record this as their code revision.
# Build from a clean checkout with `--build-arg CODE_REVISION=$(git rev-parse HEAD)`.
ARG CODE_REVISION=""

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    HUGINN_CODE_REVISION=${CODE_REVISION}

USER app
CMD ["huginn", "--help"]
