# AWS RDS PostgreSQL Cutover Runbook (Neon → Amazon RDS)

Use this runbook to switch your **already-deployed AWS Ragvion EC2 server** from Neon PostgreSQL to **Amazon RDS for PostgreSQL `db.t4g.micro` (Single-AZ, 20 GB `gp3`)** using your `$100` / 6-month AWS credits (`~$14–$17/mo`).

> **Zero Data Loss Rule:** Keep Neon **read-only and intact** for 14 days after cutover for instant rollback.

---

## Step 1 — Create Amazon RDS Instance (Same Region & VPC as EC2)

1. Open **AWS Console → RDS → Databases → Create database**.
2. Select:
   - **Standard create** → **PostgreSQL** (`16.x` — match your Neon major version).
   - **Templates:** **Free tier** (if available) or **Dev/Test** → **Single-AZ DB instance**.
   - **DB instance identifier:** `ragvion-prod-pg`
   - **Master username:** `postgres` (or `ragvion_admin`), save password securely.
   - **Instance class:** `db.t4g.micro` (2 vCPU ARM Graviton2, 1 GiB RAM).
   - **Storage:** `gp3`, `20 GiB`, autoscaling max `50 GiB`.
   - **Connectivity:** Connect to your **existing EC2 instance's VPC**, **Public access: No**.
   - **Security group:** Create `ragvion-rds-sg` with **Inbound Rule:** `PostgreSQL (TCP 5432)` ← Source = **EC2 Security Group ID** (never `0.0.0.0/0`).
   - **Initial database name:** `ragvion`
   - **Encryption:** Enable AWS KMS encryption at rest.
   - **Automated backups:** `7 days`.
3. Create a custom **Parameter Group** (`postgres16`), set **`rds.force_ssl = 1`**, and attach it to `ragvion-prod-pg`.
4. Create an **AWS Budgets** alert at `$12/mo` monthly and `$50` / `$85` cumulative so credits never surprise you.

---

## Step 2 — Export Full Backup from Neon (When Unlocked or Reset)

Run from your EC2 host (so the dump stays inside AWS and avoids extra downloads to your laptop):

```bash
# Set NEON_DIRECT_URL (non-pooler Neon hostname) in your shell session only — never commit it
export NEON_DIRECT_URL='postgresql://<USER>:<PASS>@<NEON_DIRECT_HOST>/<DB>?sslmode=require'

pg_dump "$NEON_DIRECT_URL" \
  --format=custom --no-owner --no-privileges \
  --file=ragvion_neon_backup.dump

pg_dump "$NEON_DIRECT_URL" \
  --schema-only --no-owner --no-privileges \
  --file=ragvion_neon_schema.sql
```

*(Quick check: Ragvion uses zero custom PostgreSQL extensions — verify `ragvion_neon_schema.sql` contains no `neon_*` extensions.)*

---

## Step 3 — Create Least-Privilege Roles & Restore Into RDS

```bash
export RDS_ADMIN_URL='postgresql://<ADMIN>:<PASS>@<RDS_ENDPOINT>:5432/ragvion?sslmode=require'

psql "$RDS_ADMIN_URL" <<'SQL'
CREATE ROLE ragvion_app WITH LOGIN PASSWORD 'REPLACE_STRONG_APP_PASSWORD';
GRANT CONNECT ON DATABASE ragvion TO ragvion_app;
SQL

pg_restore --dbname="$RDS_ADMIN_URL" \
  --no-owner --no-privileges --clean --if-exists \
  ragvion_neon_backup.dump

psql "$RDS_ADMIN_URL" <<'SQL'
GRANT USAGE ON SCHEMA public TO ragvion_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO ragvion_app;
GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public TO ragvion_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO ragvion_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO ragvion_app;
SQL
```

---

## Step 4 — Verify Migration Parity (All 22 Tables)

```bash
SOURCE_DATABASE_URL="$NEON_DIRECT_URL" \
TARGET_DATABASE_URL="$RDS_ADMIN_URL" \
python3 scripts/verify_postgres_migration.py
```

Ensure all 22 tables report `OK` and run Alembic migrations if target is behind `20261216_hygiene_and_foreign_keys`:

```bash
cd backend
DATABASE_URL="$RDS_ADMIN_URL" alembic upgrade head
DATABASE_URL="$RDS_ADMIN_URL" alembic current
```

---

## Step 5 — Update Production Env & Cut Over

Update your EC2 `.env.production` (keep **exact existing** `JWT_SECRET_KEY` and `DRIVE_TOKEN_ENCRYPTION_KEY` so logins, password hashes, and Drive OAuth tokens stay valid!):

```env
DATABASE_URL=postgresql+psycopg2://ragvion_app:<APP_PASSWORD>@<RDS_ENDPOINT>:5432/ragvion?sslmode=require
DB_POOL_SIZE=5
DB_MAX_OVERFLOW=5
DB_POOL_TIMEOUT_SECONDS=15
DB_POOL_RECYCLE_SECONDS=1800
DB_SSL_MODE=require
RATE_LIMIT_BACKEND=memory
BM25_DB_SYNC_INTERVAL_SECONDS=30.0
EVALUATION_IDLE_POLL_MAX_SECONDS=30
INGESTION_IDLE_POLL_MAX_SECONDS=30
```

Restart the backend container:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build backend
curl -fsS http://127.0.0.1:8000/api/v1/health
```

*(Note: on your `docker-compose.aws.yml` host, pass your actual compose filename `-f docker-compose.aws.yml`.)*

---

## Step 6 — Smoke Test & Rollback

1. Test email login & Google OAuth login.
2. Verify existing workspaces, documents, PDF preview/download, and chat history.
3. Run a `hybrid_rerank` chat query and verify inline citations.
4. Keep Neon intact for 14 days. **To roll back**, restore the previous `DATABASE_URL` in `.env.production` and restart `backend`.
