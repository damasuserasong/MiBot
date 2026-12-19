# MiBot & ATIC - AI Trading Research & Trader Intelligence Platform

[![CI](https://github.com/damasuserasong/MiBot/actions/workflows/ci.yml/badge.svg)](https://github.com/damasuserasong/MiBot/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Safety: Signals-Only & Read-Only ATIC](https://img.shields.io/badge/safety-signals--only%20%26%20read--only%20ATIC-133a29)

A modular, forex-first algorithmic trading research platform built to survive real market conditions—combining conservative out-of-sample strategy validation, behavioral mistake prevention, independent risk governance, and a strictly read-only trader intelligence collector.

---

## What Are MiBot and ATIC?

This repository houses two deliberately separated subsystems that work together while maintaining strict operational and privacy boundaries:

| Subsystem | What It Is | Core Functions | Primary Uses |
|---|---|---|---|
| **MiBot** (`src/mibot/`) | The **AI Trading Research, Risk Governance & Signals Engine** | • Collects and validates `H1`/`H4`/`D1` OHLCV data<br>• Classifies 6 causal market regimes & structural pivots<br>• Evaluates 5 rule/ML strategies + purged walk-forward meta-labeling<br>• Runs next-bar-open backtests with `2.0x` cost stress & CSCV PBO<br>• Enforces independent risk vetoes, currency exposure caps, news blackouts & `TraderMistakeProfile` sizing<br>• Runs signals-only paper replay, live MT5 closed-bar polling & HTML/Streamlit oversight | • Strategy discovery & overfitting auditing<br>• Quantifying behavioral mistake costs from trader journals<br>• Signals-only demo validation prior to any live pilot |
| **ATIC** (`src/mibot/atic/`, `src/mibot/atic_server/`) | **AI Trader Intelligence Collector** — a strictly **read-only**, privacy-first telemetry, reconciliation & central ingestion platform | • Connects read-only to MetaTrader 5 terminals (zero order placement/modification methods)<br>• Reconciles deal-level MT5 history (including partial closes) into positions & canonical 24-column journals<br>• Imports external journal & backtest CSVs while stripping PII columns<br>• Enforces device-salted anonymous IDs & granular opt-in consent (`shared_training` off by default)<br>• Exposes a local CLI, Tkinter Desktop GUI, and FastAPI ingestion + dataset preparation pipeline | • Safely turning raw broker deal history & manual logs into leak-free training/journal datasets<br>• Multi-trader opt-in data aggregation with server-side consent, deduplication, export & erasure<br>• Preparing trader-grouped, inverse-weighted Parquet snapshots for MiBot ML workflows |

### How MiBot & ATIC Work Together

```mermaid
flowchart LR
    MT5["MT5 Terminal (Read-Only)"] --> ATIC_Local["ATIC Local Collector & Desktop GUI<br/>(SQLite + Partial-Close Reconciler)"]
    CSV["Manual Journal / Backtest CSVs<br/>(PII Stripped)"] --> ATIC_Local
    ATIC_Local -- "Local 24-col CSV Export" --> MiBot_Journal["MiBot Journal Analytics &<br/>TraderMistakeProfile"]
    ATIC_Local -- "Opt-In Consented Sync<br/>(X-API-Key + Sync Queue)" --> ATIC_Srv["ATIC FastAPI Ingestion Server<br/>(Deduplication + Consent + Parquet Snapshot)"]
    ATIC_Srv -- "--prepare-dataset<br/>(Closed-Bar Enrichment + Trader Folds)" --> Prepared["Prepared Training Dataset<br/>(prepared_trades.parquet)"]
    Prepared --> MiBot_ML["MiBot Walk-Forward ML &<br/>Meta-Labeling"]
    Market["MT5 OHLCV Data<br/>(EURUSD, GBPUSD, USDJPY)"] --> MiBot_Regime["Market Structure &<br/>6-State Regime Engine"]
    MiBot_Regime --> MiBot_Strat["Strategy Selector<br/>(Trend / MeanRev / Breakout / Momentum / Sweep / ML)"]
    MiBot_ML --> MiBot_Strat
    MiBot_Journal --> MiBot_Risk["Independent RiskManager<br/>(Veto + Exposure + News Blackouts)"]
    MiBot_Strat --> MiBot_Risk
    MiBot_Risk --> Paper["Signals-Only Paper / Live-Demo Runner &<br/>HTML Oversight Dashboard"]
```

---

## Current Project Stage

**Stage:** Core Architecture, Validation & ATIC Collection/Dataset Pipeline Implemented — **Pre-Pilot Research & Data Accumulation Phase**

| Component / Phase | Status | Details |
|---|---|---|
| Market Data & Cleaning (`collect_data.py`) | **Implemented & Verified** | Live MetaQuotes-Demo MT5 datasets collected (`EURUSD`, `GBPUSD`, `USDJPY` across `H1`, `H4`, `D1`); causal `shift(1)` / closed-bar HTF alignment enforced. |
| Multi-Strategy, ML & Risk Engines | **Implemented & Verified** | 5 rule strategies, 25 causal ML features, purged walk-forward training, small-N/pooled meta-labeling, 6-state regime classifier, currency exposure limits, CSCV PBO, and `2.0x` cost stress testing. |
| ATIC Phases 1–3 & 5 (Collector & Ingestion API) | **Implemented & Verified** | Strictly read-only MT5 deal collector, 11-table WAL SQLite schema, partial-close reconciler, PII-dropping importers, offline sync client, and FastAPI server with per-agent SHA-256 keys, server consent enforcement, privacy export/erasure, and versioned Parquet snapshots. |
| ATIC Phase 4 (Local Desktop GUI) | **Implemented & Verified** | `run_atic_gui.py` (`mibot-atic-gui`) Tkinter desktop interface with 5 tabs (`Overview & Accounts`, `Collection & Positions`, `Journal & Backtest Import`, `Privacy, Consent & Sync`, `Diagnostics & Logs`). |
| ATIC Phase 6 (Central AI Dataset Prep) | **Implemented & Verified** | `prepare_atic_training_dataset()` / `run_atic_server.py --prepare-dataset`: backtest isolation, closed-bar OHLCV market enrichment, `trader_sample_weight`, deterministic `trader_group_fold` splits, and `mistake_profile.json`. |
| ATIC Phase 7 (Soak, Pilot Gate & Windows Packaging) | **Implemented & Verified** | Bounded sync queue, MT5 reconnect hardening, `run_atic_pilot.py` (demo soak + live offline/online recovery drill + Section 18 readiness gate), `packaging/atic_windows.spec`, and `scripts/package_atic_windows.py`. |
| Operational Inputs (`data/journal/`, `data/events/`) | **Pending User Data** | Real human trader journals and macroeconomic news calendars (`economic_calendar_template.csv`) have not yet been populated in the workspace. |
| Supervised Live Pilot | **Not Yet Started** | Multi-week MetaQuotes-Demo forward paper accumulation and `evaluate_live_readiness()` GO-gate clearance remain ahead before any supervised live pilot. |

---

## Core Safety, Risk & Privacy Guardrails

1. **Signals-Only & Approval-Gated Execution:** Strategies emit analytical `Signal` objects (`long`, `short`, `flat`). `MT5ExecutionEngine` defaults to `dry_run=True`, requires `require_human_approval=True`, and refuses live routing unless `ReadinessGateResult.go_for_pilot` passes.
2. **Independent Risk Veto Authority:** `RiskManager` can reject or scale down any AI or rule signal due to drawdown limits, daily/weekly loss caps, spread spikes, unsafe regimes, overlapping currency exposure, news blackouts, or calibrated `TraderMistakeProfile` blocks.
3. **ATIC Strict Read-Only Boundary:** Neither `ATICMT5Collector` nor `ATICGuiController` contains order-placement or position-modification methods.
4. **Privacy-First Telemetry:** `shared_training`, `journal_sharing`, and `backtest_sharing` consent scopes are **revoked by default**. Broker logins, account names, balances, passwords, and MT5 comments are hashed with a local device salt or stripped before storage/sync.
5. **Backtest Contamination Prevention:** Simulated backtest imports are tagged `source_type="backtest"` and automatically excluded from central training datasets unless explicitly requested with `--include-backtests`.

---

## Installation & Setup

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -e ".[all]"
   ```
   Or install directly from `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```
   > **Note:** `MetaTrader5` requires Windows x64 and a local MT5 terminal. Offline market validation, journal analytics, backtesting, ATIC CSV/GUI workflows, FastAPI ingestion tests, and `pytest` run cleanly without MT5 open.

3. **Configure environment variables** (optional if MT5 terminal is already logged in):
   Copy `.env.example` to `.env` and populate only what your workflow needs. Never commit `.env`, `.db` files, or `data/atic/atic_config.json`.

   | Variable | Required? | Scope | Purpose |
   |---|---|---|---|
   | `MT5_LOGIN` | Optional | Local MT5 | Integer MetaTrader 5 account number (only if attaching programmatically rather than using an already logged-in terminal). |
   | `MT5_PASSWORD` | Optional | Local MT5 | MetaTrader 5 terminal password (masked in `MT5Credentials`; never stored or synced by ATIC). |
   | `MT5_SERVER` | Optional | Local MT5 | Broker server name (e.g., `MetaQuotes-Demo`). |
   | `MT5_TERMINAL_PATH` | Optional | Local MT5 | Explicit path to `terminal64.exe` when multiple terminals are installed. |
   | `MIBOT_DATA_DIR` | Optional | MiBot | Override root data directory (defaults to `data`). |
   | `MIBOT_STORAGE_FORMAT` | Optional | MiBot | Storage mode (`auto`, `parquet`, `csv`, `both`; defaults to `auto`). |
   | `ATIC_ADMIN_REGISTRATION_KEY` | Optional | ATIC Server | Shared admin secret required by `POST /v1/agents/register` when running a multi-user central ingestion server. |

---

## Workflow Quickstart

### A. MiBot Research, Risk & Paper-Trading Workflow

1. **Collect or validate OHLCV market data:**
   ```powershell
   python collect_data.py --dry-run
   python collect_data.py --symbols EURUSD GBPUSD USDJPY --timeframes H1 D1 --bars 5000
   python collect_data.py --validate-file data\raw\forex\EURUSD_H1.parquet
   ```

2. **Run a conservative backtest (with optional HTF, news blackout & mistake gating):**
   ```powershell
   python run_backtest.py --data-file data\raw\forex\EURUSD_H1.parquet --htf-file data\raw\forex\EURUSD_D1.parquet --enable-risk-gate --export-journal data\journal\baseline_eurusd_h1.csv
   ```
   Additional options: `--calendar-file`, `--journal-files`, `--save-processed`, `--fast-ema`, `--slow-ema`, `--risk-pct`, `--spread-pips`, `--slippage-pips`.

3. **Analyze trader journals & build behavioral risk priors:**
   Copy `trade_journal_template.csv` into `data/journal/` (or export reconciled MT5 positions via ATIC), then run:
   ```powershell
   python analyze_journal.py --files data\journal\atic_reconciled.csv --ohlcv-file data\raw\forex\EURUSD_H1.parquet
   ```

4. **Train walk-forward ML models & benchmark strategies (with untouched 25% holdout & `2.0x` cost stress):**
   ```powershell
   python train_model.py --data-file data\raw\forex\EURUSD_H1.parquet --htf-file data\raw\forex\EURUSD_D1.parquet --min-expected-r 0.15 --output-dir models\eurusd_h1
   python benchmark_strategies.py --timeframe H4 --output-json reports\strategy_benchmark_h4.json
   python benchmark_pairs.py --output-json reports\multi_pair_benchmark.json
   python benchmark_meta.py --timeframe H4 --pooled --output-json reports\meta_pooled_h4.json
   python run_portfolio_backtest.py --timeframe H4 --strategy h4_mixed --output-json reports\portfolio_h4_mixed.json
   ```

5. **Run signals-only paper replay, live MT5 closed-bar polling & oversight dashboard:**
   ```powershell
   python run_paper.py --data-file data\raw\forex\EURUSD_H1.parquet --state-file data\paper\state.json --audit-log data\paper\decisions.jsonl --export-journal data\paper\paper_trades.csv --check-readiness
   python run_live_paper.py --once --timeframe H4 --symbols EURUSD GBPUSD USDJPY --enable-breakout
   python build_dashboard.py --state-file data\paper\state.json --audit-log data\paper\decisions.jsonl --journal-files data\paper\paper_trades.csv
   ```
   Optional interactive Streamlit UI: `streamlit run src/mibot/dashboard/app.py`.

---

### B. ATIC Local Collector, Desktop GUI & Central Dataset Pipeline

1. **Launch the read-only ATIC Desktop GUI (recommended for local use):**
   ```powershell
   python run_atic_gui.py
   ```
   Or use the installed entry point: `mibot-atic-gui`. For step-by-step trader instructions, privacy details, and consent management, see the [ATIC User Guide](docs/ATIC_USER_GUIDE.md).

2. **Use the ATIC CLI (`run_atic.py` / `mibot-atic`) for headless or scripted collection:**
   ```powershell
   python run_atic.py setup --grant-local
   python run_atic.py collect-history --days 90
   python run_atic.py import-csv path\to\journal.csv --mode journal
   python run_atic.py export-journal --output data\journal\atic_reconciled.csv
   python run_atic.py status
   ```
   Other commands: `watch`, `consent {grant,revoke} --scope ...`, `sync`, `revoke [--wipe-local --remote]`.

3. **Run the Central Ingestion API & AI Dataset Preparation (`run_atic_server.py` / `mibot-atic-server`):**
   ```powershell
   python run_atic_server.py --host 127.0.0.1 --port 8095
   python run_atic_server.py --export-parquet data\atic\snapshots
   python run_atic_server.py --prepare-dataset data\atic\snapshots\<version> --prepare-output data\processed\atic_prepared --ohlcv-dir data\raw\forex --timeframe H1
   ```
   Dataset preparation produces `prepared_trades.parquet` (validated against MiBot's 24-column journal schema, enriched with closed-bar `mkt_*` market regime context, weighted by `trader_sample_weight`, and split via leak-free `trader_group_fold`), isolated `backtest_trades.parquet` (when present), `mistake_profile.json`, and cryptographic `prep_manifest.json`.

4. **Run ATIC Phase 7 Pilot Verification & Build Windows Pilot Bundles (`run_atic_pilot.py`, `scripts/package_atic_windows.py`):**
   ```powershell
   python run_atic_pilot.py --soak-cycles 5 --poll-seconds 2 --verify-offline-sync --check-readiness --output-md reports\atic_pilot_readiness.md
   python scripts\package_atic_windows.py --mode pyinstaller --output-dir dist --version 0.1.0
   ```
   (Use `--mode portable` for a zero-build developer launcher bundle, or add `--build-installer` with `--mode pyinstaller` and Inno Setup 6 to compile `MiBot-ATIC-Setup-<version>.exe`.)

5. **Deploy the Central ATIC Server & Private MiBot Core:**
   Use [Dockerfile](Dockerfile), [render.yaml](render.yaml), or [railway.toml](railway.toml) for Tier 2 cloud hosting, and see the [Deployment Guide](docs/DEPLOYMENT.md) for the full 3-tier setup.

---

## Testing

Run the full test suite (`pytest` is preferred; `unittest` is also compatible):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Repository Structure

```text
MiBot/
├── collect_data.py                 # MT5 OHLCV collector & quality audit CLI
├── run_backtest.py                 # Conservative next-bar-open backtest CLI
├── analyze_journal.py              # Behavioral mistake attribution & risk priors CLI
├── train_model.py                  # Purged walk-forward LightGBM/HGB trainer CLI
├── benchmark_strategies.py         # 5-strategy eval vs. untouched 25% holdout benchmark
├── benchmark_pairs.py              # Multi-pair strictly-OOS benchmark
├── benchmark_meta.py               # Meta-labeling & pooled cross-pair benchmark
├── run_portfolio_backtest.py       # Shared-equity portfolio backtester & CSCV PBO audit
├── run_paper.py                    # Signals-only paper trading & live-readiness CLI
├── run_live_paper.py               # Live MT5 closed-bar polling runner
├── build_dashboard.py              # Self-contained HTML/JSON oversight dashboard CLI
├── run_atic.py                     # ATIC read-only local collector CLI
├── run_atic_gui.py                 # ATIC Desktop GUI launcher (Tkinter)
├── run_atic_pilot.py               # ATIC Phase 7 soak test, sync drill & Section 18 readiness gate
├── run_atic_server.py              # ATIC FastAPI ingestion server & dataset prep CLI
├── packaging/                      # PyInstaller specs & Inno Setup installer script
├── scripts/                        # Packaging & release verification scripts (package_atic_windows.py)
├── site/                           # Always-on static web portal (landing, download & docs hub)
├── Dockerfile                      # Non-root container image for central ATIC FastAPI server
├── render.yaml                     # Render Blueprint with persistent /var/data/atic disk
├── railway.toml                    # Railway Dockerfile deploy + healthcheck config
├── trade_journal_template.csv      # Canonical 24-column trader journal template
├── economic_calendar_template.csv  # Macroeconomic news blackout calendar template
├── src/mibot/                      # Core packages (data, intelligence, signals, risk,
│                                   # events, execution, ml, backtest, journal,
│                                   # monitoring, paper, dashboard, atic, atic_server)
└── tests/                          # Automated unit & integration tests
```

---

## Documentation

- [Architecture Specification](docs/ARCHITECTURE.md)
- [Brand Guidelines (v1.1)](docs/BRAND_GUIDELINES.md)
- [Production Deployment & Distribution Guide](docs/DEPLOYMENT.md)
- [ATIC Trader User Guide](docs/ATIC_USER_GUIDE.md)
- [Project Change Log](CHANGELOG.md)

---

## Research & Risk Disclaimer

MiBot and ATIC are provided strictly for algorithmic trading research, behavioral analytics, and educational evaluation. Nothing in this repository constitutes investment or financial advice, nor does historical backtest or paper-trading performance guarantee future live results. Trading leveraged foreign exchange carries substantial risk of loss; always validate changes in demo/paper environments under realistic cost stress before considering any supervised live pilot.
