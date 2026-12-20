# syntax=docker/dockerfile:1.7

# Render builds this Dockerfile twice, selecting the frontend or backend
# runtime through the RAGVION_RUNTIME build argument. Local Compose builds keep
# selecting their explicit targets as before.
ARG RAGVION_RUNTIME=backend-runtime

# Frontend dependencies and production build.
FROM node:24.22.3-alpine3.24 AS frontend-deps
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci

FROM frontend-deps AS frontend-build
ARG NEXT_PUBLIC_API_URL=/api/v1
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}
ENV NEXT_TELEMETRY_DISABLED=1
COPY frontend/ ./
RUN npm run build

FROM node:24.22.3-alpine3.24 AS frontend-runtime
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
WORKDIR /app
COPY --from=frontend-build --chown=node:node /app/public ./public
COPY --from=frontend-build --chown=node:node /app/.next/standalone ./
COPY --from=frontend-build --chown=node:node /app/.next/static ./.next/static
USER node
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "server.js"]

# Backend dependencies are installed in a build stage so compilers do not ship
# in the final API and migration images.
FROM python:3.12.16-slim-bookworm AS backend-build
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv ${VIRTUAL_ENV}
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt ./requirements.txt
# Install CPU-only PyTorch first so sentence-transformers does not pull multi-GB CUDA wheels.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" && \
    pip install --no-cache-dir -r requirements.txt

FROM python:3.12.16-slim-bookworm AS backend-runtime
ENV VIRTUAL_ENV=/opt/venv \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/ragvion
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
WORKDIR /app
RUN groupadd --system ragvion && useradd --system --gid ragvion --create-home ragvion && \
    mkdir -p /app/storage /app/data /home/ragvion/.cache && \
    chown -R ragvion:ragvion /app /home/ragvion
COPY --from=backend-build /opt/venv /opt/venv
COPY --chown=ragvion:ragvion backend/app ./app
COPY --chown=ragvion:ragvion backend/alembic ./alembic
COPY --chown=ragvion:ragvion backend/alembic.ini ./alembic.ini
USER ragvion
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=5 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/api/v1/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips=\"${FORWARDED_ALLOW_IPS:-127.0.0.1}\" --timeout-graceful-shutdown 30"]

# Render service environment variables are available as Docker build args, so
# each web service can choose a different final runtime stage.
FROM ${RAGVION_RUNTIME} AS runtime
