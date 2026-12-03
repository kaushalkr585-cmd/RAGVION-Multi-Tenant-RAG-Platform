# Deployment and operations

## Architecture

The Compose stack runs Next.js, FastAPI, PostgreSQL, Qdrant, an independent evaluation worker, and Nginx. Nginx is the only published application service. It serves the frontend and proxies `/api/` to FastAPI with response buffering disabled so chat SSE remains streaming. Evaluation runs are queued in PostgreSQL and claimed atomically by worker processes; per-case results and worker leases are persisted. On worker restart, expired leases are requeued and completed cases are skipped. On API restart, queued work remains available. The in-process BM25 index is rehydrated from SQL-backed chunks. Uploaded source files are stored in a persistent volume; embeddings and metadata live in PostgreSQL and Qdrant.

## Local Docker startup

```sh
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

Open `http://localhost:3000`. Set `GROQ_API_KEY` or `NVIDIA_API_KEY` in `.env` to enable live model calls; configure Google credentials only when using OAuth or Drive integration. Do not commit real credentials. The development defaults are intentionally not suitable for production.

The `evaluation-worker` service is independent of the API and shares its database, Qdrant, uploaded-file volume, and model cache. `EVALUATION_WORKER_COUNT` controls concurrent run slots in each worker container; case-level concurrency is separately limited by `EVALUATION_MAX_CONCURRENCY` (and the NVIDIA-specific cap). Additional worker containers can be started with Compose replicas. For hosts that cannot run a persistent background service, deploy a separate always-on worker service from the same image with command `python -m app.worker`, the same database and provider settings, and network access to PostgreSQL and Qdrant. A web-only or scale-to-zero deployment cannot guarantee prompt queue execution or restart-safe processing.

To stop while retaining data, run `docker compose down`. To remove all persisted databases, vector data, files, and model cache, run `docker compose down -v` (destructive).

## Production rollout

### Prerequisites

- A Linux host with Docker Engine and Compose v2.
- A DNS name pointing at the host and TLS termination at a trusted load balancer or TLS proxy. Compose's Nginx listener is plain HTTP; do not expose it directly to the public internet without TLS termination and firewalling.
- A GHCR account/repository with packages available to the host.
- Provider and OAuth credentials configured for the deployment.

### Configure secrets

```sh
cp .env.production.example .env.production
```

Set `RAGVION_DOMAIN`, both image references, a unique long random `POSTGRES_PASSWORD`, `JWT_SECRET_KEY`, and all credentials needed by the enabled integrations. Set `FRONTEND_URL`, `GOOGLE_OAUTH_REDIRECT_URI`, and `CORS_ORIGINS` to the public HTTPS origin. `DRIVE_TOKEN_ENCRYPTION_KEY` should be a stable dedicated secret in production. For negative feedback notifications, set `RESEND_API_KEY` as a backend secret, `OWNER_NOTIFICATION_EMAIL` to the notification recipient, and `EMAIL_FROM` to an address verified in Resend. Keep `.env.production` readable only by the deployment account (for example, mode `0600`) and out of source control.

The GHCR images produced by Actions are named `ghcr.io/<owner>/<repository>-backend` and `ghcr.io/<owner>/<repository>-frontend`. Use immutable `sha-<commit>` tags for a rollout; set those exact references in `.env.production`.

### Start or update

```sh
docker login ghcr.io
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.prod.yml pull
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.prod.yml up -d
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.prod.yml ps
```

The one-shot `db-migrate` service applies Alembic migrations before the API starts. Back up PostgreSQL and Qdrant before deploying schema or embedding changes. The backend health check covers API and Qdrant readiness; inspect `docker compose logs db-migrate backend nginx` if startup fails. The Compose health endpoint is `/api/v1/health` internally; externally, check `http(s)://<domain>/api/v1/health` through the TLS terminator.

### Persistence and backups

Compose uses named volumes for PostgreSQL, Qdrant, uploaded files, and model cache. Back up PostgreSQL with `pg_dump` and Qdrant using its snapshot API or a consistent volume snapshot while writes are stopped. Include `ragvion_storage` in backups because it holds uploaded source files; Qdrant alone is not enough to restore original documents. Store backups off-host and periodically test restoration. The model cache can be rebuilt and does not need backup.

Do not use `docker compose down -v` on a production deployment. To roll back, restore the previous image SHA references and roll back data only with a tested database/vector backup plan; Alembic downgrades are not assumed safe.

## GitHub Actions CI/CD

`.github/workflows/ci-cd.yml` runs backend tests, Ruff, Bandit, pip-audit, frontend lint/build, and an npm production dependency audit on pull requests and pushes. Pull requests also build both container targets without publishing. A successful push to `main` or a `v*` tag publishes separate backend and frontend images to GHCR with branch/tag and immutable SHA tags. The workflow uses the repository's `GITHUB_TOKEN`; grant package write access if repository organization policy requires it. Protect `main` with the workflow checks before merging.

The workflow builds and publishes images; it does not SSH into a server or deploy automatically. A production rollout is a deliberate host-side Compose update using the immutable image tags above. This keeps deployment credentials out of CI until a deployment target and secret-management policy are defined.

## Environment and image notes

- Do not pass `.env`, `.env.production`, OAuth files, model caches, databases, uploads, local builds, or test artifacts into Docker build contexts. `.dockerignore` excludes them.
- The backend and frontend runtime containers run as unprivileged users. PostgreSQL and Qdrant ports stay on the internal Compose network.
- Frontend `NEXT_PUBLIC_API_URL` is baked into the image at build time and defaults to same-origin `/api/v1`.
- On memory-constrained hosts, set `RERANKER_FORCE_FALLBACK=true` to skip loading the PyTorch cross-encoder and use lightweight token-overlap reranking. Dense embeddings and BM25 retrieval remain enabled.
- Nginx disables proxy buffering and permits long API streams; preserve those settings when adding an upstream proxy.
- Set the Compose `HTTP_PORT` only for local use or behind a properly configured TLS terminator.

## Database migrations

Create and review migrations with the existing Alembic environment:

```sh
cd backend
alembic revision --autogenerate -m "describe_change"
alembic upgrade head
```

Commit the migration and deploy it through `db-migrate`; do not run production migrations manually in parallel with app startup.
