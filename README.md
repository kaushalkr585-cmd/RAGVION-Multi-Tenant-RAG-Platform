# Ragvion

Ragvion is a document-grounded chat platform built with Next.js and FastAPI. This repository includes a Docker Compose deployment for the frontend, API, PostgreSQL, Qdrant, and Nginx reverse proxy.

## Run locally with Docker

1. Install Docker Desktop or Docker Engine with the Compose plugin.
2. Copy `.env.example` to `.env` and add provider credentials if you want live LLM and Google integrations. The example defaults to the app's development/mock integrations.
   To receive negative feedback alerts, configure `RESEND_API_KEY`, `OWNER_NOTIFICATION_EMAIL`, and `EMAIL_FROM` in this backend environment. Set the sender to a Resend verified address in production.
3. Start the stack:

   ```sh
   docker compose up --build -d
   ```

4. Open `http://localhost:3000`. Nginx is the only published application port; it serves the web app and forwards `/api/` to FastAPI.

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for production rollout, backups, secrets, and CI/CD.

## Run checks without Docker

Backend:

```sh
python -m pip install -r backend/requirements-dev.txt
ruff check backend/app backend/tests
pytest -q backend/tests
```

Frontend:

```sh
cd frontend
npm ci
npm run lint
npm run build
```
