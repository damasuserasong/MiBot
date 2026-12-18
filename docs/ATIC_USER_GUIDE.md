# ATIC User Guide — Read-Only Trader Data Collection & Privacy Controls

**ATIC (AI Trader Intelligence Collector)** is a strictly **read-only** companion tool that records your MetaTrader 5 trade history and manual trader journals for behavioral analysis and optional, opt-in AI research.

> **Safety Guarantee:** ATIC has **no order execution, stop-loss modification, or position-closing capability**. It only reads closed/historical activity and CSV logs.

---

## 1. Quick Launch

- **Desktop GUI (Recommended):**
  ```powershell
  python run_atic_gui.py
  ```
  (Or run `mibot-atic-gui` if installed via `pip install -e .`)
- **Command-Line Interface:**
  ```powershell
  python run_atic.py setup --grant-local
  python run_atic.py collect-history --days 90
  python run_atic.py export-journal --output data\journal\atic_reconciled.csv
  python run_atic.py status
  ```

---

## 2. What Is Collected vs. What Is Never Collected

| Category | Collected (Local SQLite & Optional Opt-In Sync) | Never Collected / Stripped |
|---|---|---|
| **Identity** | Random device-salted `trader_id`, `agent_id`, pseudonymous `account_id` | Your name, email address, real MT5 login number, account password |
| **Account Info** | Broker server name, account currency, account type (`demo`, `contest`, `real`, `unknown`) | Account balance, equity, margin, personal profile details |
| **MT5 Deals** | Deal/order/position tickets, `symbol`, side, entry/exit type (`deal_in`, `deal_out`, `deal_in_out`, `deal_out_by`), volume, price, `sl`, `tp`, commission, swap, realized profit, reason, `magic`, UTC timestamp | MT5 trade comments (`comment`), deposits/withdrawals/credit adjustments |
| **CSV Imports** | Allowlisted columns only (`symbol`, `direction`, `entry_time`, `exit_time`, prices, `sl`/`tp`, size, profit, fees, `reason_for_entry`, `followed_plan`, `mistake_tag`/`mistake_tags`, `notes`, `mode`) | Any extra column (`name`, `email`, `account_number`, `password`, `balance`, etc.) |

> **Free-Text Reminder:** Do not write personal names, emails, or account numbers inside `reason_for_entry` or `notes`, as allowlisted note text is preserved as written.

---

## 3. Granular Consent Scopes

All remote sharing is **revoked by default**:

| Scope | Default | Purpose |
|---|---|---|
| `local_collection` | Explicit opt-in (`--grant-local` or GUI checkbox) | Permits reading local MT5 history and importing CSV files into your local SQLite database (`data/atic/atic.db`). |
| `shared_training` | `revoked` (Off) | Permits anonymized trade records to queue and upload to a configured central ATIC ingestion server. |
| `journal_sharing` | `revoked` (Off) | Includes allowlisted journal mistake tags and notes when `shared_training` is also granted. |
| `backtest_sharing` | `revoked` (Off) | Includes CSV backtest imports (always tagged `source_type="backtest"`) when `shared_training` is also granted. |

---

## 4. Common Workflows

### A. Collect MT5 History & Export for MiBot Journal Analytics
1. Open your MetaTrader 5 terminal and ensure you are logged into the account you want to observe.
2. In **ATIC Desktop GUI** (`run_atic_gui.py`):
   - Open **Privacy, Consent & Sync** and enable **Local MT5 & CSV Collection**.
   - Open **Collection & Positions**, set history days (default `90`), and click **Collect MT5 History** (or **Poll MT5 Once** for incremental updates).
   - Click **Export MiBot 24-Col Journal CSV** and save to `data/journal/atic_reconciled.csv`.
3. Analyze behavioral mistake costs in MiBot:
   ```powershell
   python analyze_journal.py --files data\journal\atic_reconciled.csv --ohlcv-file data\raw\forex\EURUSD_H1.parquet
   ```

### B. Import Manual Journals or Simulated Backtest CSVs
- In the **Journal & Backtest Import** tab (or via `python run_atic.py import-csv <path> --mode journal|backtest`), non-allowlisted columns are stripped automatically before storage.
- Backtest records are isolated with `source_type="backtest"` so they cannot contaminate live/demo trading statistics.

### C. Sync to a Central Ingestion Server (Optional Opt-In)
1. In **Privacy, Consent & Sync**, either:
   - Enter your **Server URL** and **Invite Code** and click **Register Device** (or `python run_atic.py setup --server <URL> --invite-code <CODE>`), **or**
   - Enter your **Server URL** and pre-issued **API Key** and click **Save Server Config**.
2. Explicitly grant `shared_training` (and optionally `journal_sharing` / `backtest_sharing`).
3. Click **Sync Pending Now** (or `python run_atic.py sync`). If offline, records remain queued safely in SQLite until acknowledged.

### D. Revoke Consent & Delete Data
- **CLI:**
  ```powershell
  python run_atic.py revoke --wipe-local --remote
  ```
- **Desktop GUI:** Click **Revoke All Consents & Clear Queue** under **Privacy, Consent & Sync**.
- Revoking consent stops sharing immediately, clears pending local upload queues, and (with `--remote` or server sync enabled) triggers server-side erasure via `POST /v1/privacy/deletion`.

---

## 5. Pilot Verification & Windows Packaging

Before distributing ATIC to pilot testers or running extended demo sessions:

1. **Run the Section 18 Pilot Readiness Check, Offline/Online Recovery Drill & Demo Soak Test:**
   ```powershell
   python run_atic_pilot.py --soak-cycles 5 --poll-seconds 2 --verify-offline-sync --check-readiness
   ```
   (Use `--output-json` or `--output-md` to export an audit report.)

2. **Build a Windows Pilot Bundle:**
   - **Portable launcher bundle (no extra dependencies):**
     ```powershell
     python scripts\package_atic_windows.py --mode portable --output-dir dist
     ```
     Creates `dist/MiBot-ATIC-Portable/` with Windows `.bat` launchers (`Launch-ATIC-GUI.bat`, `Launch-ATIC-CLI.bat`, `Launch-ATIC-Pilot-Check.bat`), documentation, `SHA256SUMS.txt`, and `package_manifest.json`.
   - **Standalone PyInstaller executable bundle:**
     ```powershell
     pip install -e ".[packaging]"
     python scripts\package_atic_windows.py --mode pyinstaller --output-dir dist
     ```
     Verifies read-only safety before building `dist/MiBot-ATIC/MiBot-ATIC.exe` with `SHA256SUMS.txt`.
