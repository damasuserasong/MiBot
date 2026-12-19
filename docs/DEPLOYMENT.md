# Production Deployment & Distribution Guide

This guide covers how to distribute **ATIC** to external traders **without sharing the MiBot source repository**, and how to host the **ATIC Central Ingestion API** and **MiBot Core Engine** cleanly across three tiers.

```mermaid
flowchart LR
    T1["Tier 1: Traders' Windows PCs<br/>MiBot-ATIC.exe + MT5 (Read-Only)<br/>Data in %LOCALAPPDATA%\\MiBot-ATIC\\data"] -- "HTTPS + X-API-Key<br/>(Opt-In Sync)" --> T2["Tier 2: Cloud ATIC API (Linux/Docker)<br/>run_atic_server.py + Persistent Volume<br/>Render / Railway / VPS + TLS"]
    T2 -- "Export Versioned Parquet<br/>(--export-parquet)" --> T3["Tier 3: Private MiBot Windows VPS<br/>--prepare-dataset + ML Training +<br/>run_live_paper.py + Oversight Dashboard"]
```

---

## Tier 1: Distributing ATIC to Traders (No Repository Shared)

The PyInstaller spec (`packaging/atic_windows.spec`) packages **only** `run_atic_gui.py`, `src/mibot/atic/`, Python runtime, and `docs/ATIC_USER_GUIDE.md`. Strategy engines, ML trainers, FastAPI server code, and `.env` credentials are excluded. When launched as a packaged executable (`sys.frozen == True`), ATIC automatically stores its local config (`atic_config.json`) and SQLite store (`atic.db`) in `%LOCALAPPDATA%\MiBot-ATIC\data`.

### 1. Build Standalone Windows Bundle
```powershell
pip install -e ".[packaging]"
python scripts\package_atic_windows.py --mode pyinstaller --output-dir dist --version 0.1.0
```
Outputs `dist\MiBot-ATIC\MiBot-ATIC.exe` alongside `SHA256SUMS.txt` and `package_manifest.json`.

### 2. Optional Windows Installer (`Setup.exe`)
With [Inno Setup 6](https://jrsoftware.org/isinfo.php) installed:
```powershell
python scripts\package_atic_windows.py --mode pyinstaller --output-dir dist --version 0.1.0 --build-installer
```
Compiles `packaging/atic_installer.iss` into a per-user installer `dist\MiBot-ATIC-Setup-0.1.0.exe` (and `.sha256`) that requires no Windows administrator privileges.

### 3. Trader Onboarding with Invite Code
Instead of manually creating and emailing per-trader API keys:
1. Give each trader the hosted HTTPS URL (e.g., `https://atic.yourdomain.com`) and your shared `ATIC_ADMIN_REGISTRATION_KEY` invite code.
2. In **MiBot-ATIC**, the trader opens **Privacy, Consent & Sync**, enters **Server URL** and **Invite Code**, and clicks **Register Device**.
3. ATIC calls `POST /v1/agents/register`, saves the issued per-installation `api_key` locally, and leaves all remote sharing scopes **revoked by default** until the trader explicitly checks them.

---

## Tier 2: Hosting the Central ATIC Ingestion Server (Cloud)

`run_atic_server.py` automatically honors standard cloud environment variables (`PORT`, `ATIC_HOST`, `ATIC_DB_PATH`, `ATIC_ADMIN_REGISTRATION_KEY`).

### Option A — Docker (Any Linux VPS + Caddy/Nginx TLS)
```bash
docker build -t mibot-atic-server .
docker run -d \
  --name mibot-atic-server \
  --restart unless-stopped \
  -p 8095:8095 \
  -v atic_data:/var/data/atic \
  -e ATIC_ADMIN_REGISTRATION_KEY="replace-with-strong-secret" \
  mibot-atic-server
```
Terminate HTTPS in front of port `8095` using Caddy, Nginx, or a cloud load balancer.

### Option B — Render (`render.yaml`)
1. Connect this repository in Render as a **Blueprint** (`render.yaml` is at repo root).
2. Enter a strong secret for `ATIC_ADMIN_REGISTRATION_KEY` when prompted (`sync: false`).
3. Render automatically provisions HTTPS, mounts a 5 GB persistent disk at `/var/data/atic`, and monitors `/health`.

### Option C — Railway (`railway.toml`)
1. Deploy from this repository on Railway (`railway.toml` configures the `Dockerfile` build and `/health` check).
2. Attach a persistent volume mounted at `/var/data/atic`.
3. Set service environment variables: `ATIC_HOST=0.0.0.0`, `ATIC_DB_PATH=/var/data/atic/central_ingestion.db`, and `ATIC_ADMIN_REGISTRATION_KEY=<your-invite-secret>`.

### Persistent PostgreSQL Storage (Supabase + Render Free)
When hosting `mibot-atic-server` on **Render Free tier**, the local container disk resets whenever the service sleeps or redeploys. Set **`ATIC_DATABASE_URL`** (or standard `DATABASE_URL`) to a PostgreSQL URI so all registered agents, consent states, ingested records, and audit logs persist across restarts at \$0:

1. In Supabase Dashboard (**Connect** → **Session Pooler** or **Transaction Pooler** — choose the **IPv4-compatible Pooler URI**, port `5432` or `6543`, not the IPv6-only direct URI).
2. Add `ATIC_DATABASE_URL` in Render → **Environment** (`https://dashboard.render.com/web/srv-dcigbmrl550s738s2h7g`) and paste the URI (keep the password private; never commit it).
3. After Render redeploys, open `/health` — it should report:
   ```json
   {"status":"ok","service":"atic_ingestion","storage":"postgres"}
   ```
4. Export consented training snapshots directly from PostgreSQL anytime using `--database-url`:
   ```powershell
   python run_atic_server.py --database-url "$env:ATIC_DATABASE_URL" --export-parquet data\atic\snapshots
   ```

The standalone Windows desktop app (`MiBot-ATIC.exe`) connects only over HTTPS to the ingestion API and **does not require any rebuild** when switching the server backend from SQLite to PostgreSQL.

---

## Tier 3: Running Private MiBot Core (Private Windows VPS)

Keep strategy research, ML training, paper/live MT5 polling, and broker credentials on a private Windows VPS (never exposed publicly):

1. **Pull consented central snapshots & prepare AI datasets:**
   ```powershell
   python run_atic_server.py --db-path path\to\central_ingestion.db --export-parquet data\atic\snapshots
   python run_atic_server.py --prepare-dataset data\atic\snapshots\<version> --prepare-output data\processed\atic_prepared --ohlcv-dir data\raw\forex --timeframe H1
   ```
2. **Schedule MiBot closed-bar paper polling (`run_live_paper.py`) & dashboard refresh:**
   Run `python run_live_paper.py --once --timeframe H4 --symbols EURUSD GBPUSD USDJPY --enable-breakout` on Windows Task Scheduler aligned to H4/H1 closes, inspect `reports/oversight_dashboard.html`, and keep `MT5ExecutionEngine` in `dry_run=True` until `evaluate_live_readiness()` reports `GO`.
