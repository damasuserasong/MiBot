# MiBot Architecture Specification

## 1. Guiding Principles

1. **Signals-only first:** Strategies emit analytical `Signal` objects (`long`, `short`, `flat` with confidence, stop/target levels, and rationale) with zero automated order execution interfaces.
2. **Forex first, multi-asset ready:** Initial collection targets `EURUSD`, `GBPUSD`, and `USDJPY` (`H1` and `D1`) via MetaTrader 5, while normalizing all market data into a shared canonical schema so crypto (`ccxt`) and equities adapters plug in without downstream rewrites.
3. **Zero hardcoded secrets:** Broker terminal paths and credentials load exclusively from environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `MT5_TERMINAL_PATH`) or an untracked `.env` file, and passwords are masked in object representations.
4. **Parquet-first with safe CSV fallback:** Storage defaults to `auto`, writing Parquet when `pyarrow` or `fastparquet` is available and falling back to CSV with an explicit warning when no Parquet engine is installed.
5. **Trader-mistake feedback loop:** Human live, paper, and backtested trades—including behavioral errors—are validated against a controlled schema and deterministic mistake rules before entering feature engineering or ML training.

## 2. Repository Layout

```text
MiBot/
├── collect_data.py              # Root CLI wrapper for MT5 collection & OHLCV audits
├── run_backtest.py              # Root CLI wrapper for data cleaning & baseline backtests
├── analyze_journal.py           # Root CLI wrapper for trader journal mistake analytics
├── train_model.py               # Root CLI wrapper for purged walk-forward ML training
├── run_paper.py                 # Root CLI wrapper for paper-trading replay & readiness gate
├── build_dashboard.py           # Root CLI wrapper for self-contained HTML/JSON oversight reports
├── benchmark_pairs.py           # Root CLI wrapper for multi-pair strictly-OOS benchmarks
├── benchmark_meta.py            # Root CLI wrapper for OOS meta-labeling trade-quality benchmarks
├── benchmark_strategies.py      # Root CLI wrapper for 5-strategy holdout & 2x cost-stress benchmarks
├── run_portfolio_backtest.py    # Root CLI wrapper for shared-equity portfolio & CSCV PBO audit
├── run_live_paper.py            # Root CLI wrapper for live MT5 closed-bar paper polling
├── run_atic.py                  # Root CLI wrapper for read-only ATIC local collector
├── run_atic_gui.py              # Root CLI wrapper for read-only ATIC Tkinter desktop GUI
├── run_atic_pilot.py            # Root CLI wrapper for ATIC soak, sync drill & pilot readiness gate
├── run_atic_server.py           # Root CLI wrapper for ATIC FastAPI server & dataset preparation
├── packaging/
│   └── atic_windows.spec        # PyInstaller spec for MiBot-ATIC Windows Desktop bundle
├── scripts/
│   └── package_atic_windows.py  # Reproducible Windows portable/PyInstaller pilot packager
├── trade_journal_template.csv   # Canonical 24-column CSV header for trader logs
├── economic_calendar_template.csv # Canonical CSV header for macroeconomic news events
├── pyproject.toml               # Package metadata, optional extras, pytest config
├── requirements.txt             # Phase 1 dependency list
├── .env.example                 # Environment variable template
├── .gitignore                   # Ignores caches, .env, generated datasets, mlruns
├── CHANGELOG.md                 # Project decision and milestone log
├── README.md                    # Setup and quickstart guide
├── docs/
│   └── ARCHITECTURE.md          # System architecture and schemas
├── data/
│   ├── raw/                     # Raw canonical OHLCV by asset_class/SYMBOL_TF.*
│   ├── processed/               # Cleaned features & aligned datasets
│   ├── journal/                 # Imported & validated trader journal files
│   └── paper/                   # Persistent paper-trading state, audit logs & journals
├── models/                      # Saved TrainedSignalModel bundles (model.joblib + metadata)
├── reports/                     # Generated HTML and JSON oversight dashboard reports
├── src/mibot/
│   ├── config.py                # Env loading, MT5Credentials, ProjectPaths, CollectionConfig
│   ├── data/
│   │   ├── schema.py            # Canonical OHLCV_COLUMNS, normalize_ohlcv, audit_ohlcv
│   │   ├── cleaning.py          # clean_ohlcv, session tags, causal features, HTF alignment
│   │   ├── storage.py           # Parquet/CSV format resolution, save_ohlcv, load_ohlcv
│   │   ├── cli.py               # Argument parsing, dry-run, validation, collection runner
│   │   └── collectors/
│   │       ├── base.py          # MarketDataCollector ABC
│   │       └── mt5.py           # MetaTrader 5 collector with injectable test client
│   ├── journal/
│   │   ├── schema.py            # JOURNAL_COLUMNS, vocabularies, template writer
│   │   ├── validator.py         # CSV loader, schema/consistency checks, mistake rules
│   │   ├── analytics.py         # Mistake-cost analytics & closed-bar market enrichment
│   │   └── cli.py               # Journal analytics CLI
│   ├── signals/
│   │   ├── base.py              # SignalSide, Signal, SignalStrategy (no execution)
│   │   ├── baseline.py          # EMAATRTrendStrategy rule-based crossover signals
│   │   ├── mean_reversion.py    # MeanReversionStrategy for sideways regimes
│   │   ├── ml_strategy.py       # MLSignalStrategy, PrecomputedProbabilityStrategy & MetaFilteredStrategy
│   │   └── selector.py          # Regime-aware StrategySelector & DecisionAuditRecord
│   ├── intelligence/
│   │   ├── structure.py         # Causal swing pivots, liquidity sweeps, Wilder ADX
│   │   └── regime.py            # Six-state MarketRegime classifier
│   ├── events/
│   │   └── calendar.py          # EconomicCalendar & currency-aware news blackouts
│   ├── risk/
│   │   ├── exposure.py          # Forex currency exposure decomposition
│   │   └── engine.py            # Independent RiskManager with hard veto authority
│   ├── ml/
│   │   ├── features.py          # 25 causal ML_FEATURE_COLUMNS, HTF context & EV threshold
│   │   ├── walk_forward.py      # Purged chronological train/test fold generator
│   │   ├── trainer.py           # Calibrated LightGBM / HGB walk-forward trainer
│   │   ├── benchmark.py         # Multi-pair strictly-OOS & 2x stress benchmark runner
│   │   ├── meta_label.py        # Bar-purged meta-labeling dataset & trade-quality trainer
│   │   ├── meta_cli.py          # Unfiltered vs. OOS meta-filtered benchmark CLI
│   │   └── cli.py               # Walk-forward training & OOS comparison CLI
│   └── backtest/
│       ├── metrics.py           # Sortino, recovery factor, Deflated Sharpe Ratio (DSR)
│       ├── engine.py            # Next-bar-open simulator, stress testing, journal bridge
│       └── cli.py               # Backtest & cost-stress runner CLI
│   ├── monitoring/
│   │   ├── health.py            # SystemHealthMonitor, feed/heartbeat & kill-switch policy
│   │   ├── drift.py             # Rolling expectancy, drawdown & slippage drift detector
│   │   └── readiness.py         # Staged GO / NO-GO live-pilot promotion gate
│   ├── paper/
│   │   ├── runner.py            # Persistent signals-only PaperTradingEngine
│   │   └── cli.py               # Paper replay & readiness CLI
│   └── dashboard/
│       ├── data.py              # Shared DashboardPayload aggregator & JSONL reader
│       ├── html_renderer.py     # Zero-dependency HTML5 + inline SVG report renderer
│       ├── app.py               # Optional interactive Streamlit oversight UI
│       └── cli.py               # Static HTML/JSON report CLI
│   ├── atic/
│   │   ├── schemas.py           # Strict PII allowlists, ConsentScope & ATIC models
│   │   ├── database.py          # 11-table WAL-mode SQLite store & sync queue
│   │   ├── privacy.py           # Device-salted anonymous IDs & ConsentManager
│   │   ├── reconciler.py        # Partial-close deal-to-position & 24-col journal bridge
│   │   ├── mt5_collector.py     # Strictly read-only MT5 deal & order collector
│   │   ├── importers.py         # PII-stripping journal and backtest CSV importers
│   │   ├── sync.py              # Offline-resilient batch uploader
│   │   ├── gui.py               # Read-only ATICGuiController & Tkinter Desktop UI
│   │   ├── soak.py              # Multi-cycle MT5 demo soak & offline/online sync recovery drill
│   │   ├── pilot_gate.py        # Section 18 Acceptance Criteria pilot readiness evaluator
│   │   ├── pilot_cli.py         # Phase 7 soak, sync drill & readiness CLI
│   │   └── cli.py               # Local ATIC collector CLI
│   └── atic_server/
│       ├── store.py             # Central SQLite store with hashed API keys & consent
│       ├── service.py           # Auth, server-side consent enforcement & Parquet export
│       ├── dataset_prep.py      # AI dataset reconstruction, market enrichment & trader folds
│       └── app.py               # FastAPI ingestion API & dataset preparation CLI
└── tests/                       # Unit and CLI tests (unittest & pytest compatible)
```

## 3. Data Flow

```mermaid
flowchart LR
    MT5["MT5Collector / Future Adapters"] --> Norm["normalize_ohlcv()"]
    Norm --> Audit["audit_ohlcv() -> DataQualityReport"]
    Audit --> Raw["data/raw/<asset_class>/<SYMBOL>_<TF>.parquet|csv"]
    Raw --> Clean["clean_ohlcv() + add_baseline_features()"]
    Clean --> HTF["align_higher_timeframe() (zero look-ahead)"]
    HTF --> MLFeat["build_ml_features() + build_triple_barrier_labels()"]
    MLFeat --> WF["train_walk_forward() (purged splits, LightGBM / HGB)"]
    WF --> Strat["SignalStrategy (EMAATRTrendStrategy / MLSignalStrategy)"]
    Strat --> Signals["Signal (long/short/flat, confidence)"]
    Signals --> BT["run_backtest() (next-bar-open, spread+slippage)"]
    BT --> JBridge["trades_to_journal_df()"]
    JournalCSV["Trader Journal CSV"] --> JLoad["import_journal_files()"]
    JBridge --> JVal["validate_journal() + analyze_journal()"]
    JLoad --> JVal
    Clean --> JEnrich["enrich_journal_with_market_context() (closed bars)"]
    JVal --> JEnrich
```

## 4. Canonical Schemas

### 4.1 OHLCV Market Data (`OHLCV_COLUMNS`)

| Column | Type | Notes |
|---|---|---|
| `timestamp_utc` | UTC datetime | Sorted ascending, deduplicated |
| `symbol` | string | Uppercase instrument symbol (e.g. `EURUSD`) |
| `asset_class` | string | Lowercase (`forex`, `crypto`, `stocks`) |
| `timeframe` | string | Uppercase (`M1`..`W1`, initially `H1`, `D1`) |
| `source` | string | Collector identifier (e.g. `mt5`) |
| `open`, `high`, `low`, `close` | float64 | Positive OHLC prices |
| `volume`, `spread` | float64 | Non-negative volume (`tick_volume` fallback) and spread |

`audit_ohlcv()` verifies non-empty rows, zero nulls, unique strictly monotonic timestamps, valid OHLC bounds (`high >= max(open, close)`, `low <= min(open, close)`), positive prices, and non-negative volumes. Weekend/holiday gaps (`gap_count`) are tracked as informational metrics without failing forex structural validation.

### 4.2 Trader Journal (`JOURNAL_COLUMNS`) & Mistake Taxonomy

`trade_journal_template.csv` defines 24 columns capturing trade provenance (`trade_id`, `source_type` in `{live, backtest, paper}`, `trader_id`), instrument context (`asset_class`, `symbol`, `timeframe`, `direction`, `setup_tag`), execution metrics (`entry_time_utc`, `exit_time_utc`, `entry_price`, `exit_price`, `stop_loss`, `take_profit`, `position_size`, `risk_pct`, `pnl_pips`, `pnl_amount`, `r_multiple`), and behavioral labels (`followed_plan`, `mistake_tags`, `emotion_state`, `session`, `notes`).

Controlled `mistake_tags` values (semicolon-delimited): `none`, `early_exit`, `late_entry`, `moved_stop_loss`, `oversized_position`, `revenge_trade`, `fomo_entry`, `ignored_htf_bias`, `traded_high_impact_news`, `no_stop_loss`, `plan_violation`.

Automated rule checks in `detect_rule_mistakes()` flag:
- `no_stop_loss`: missing `stop_loss`
- `oversized_position`: `risk_pct > max_risk_pct` (default `2.0%`)
- `plan_violation`: `followed_plan == False`
- `revenge_trade`: new entry by the same `trader_id` and `symbol` within 15 minutes after a losing trade exit

## 5. Cleaning, Anti-Look-Ahead & Backtest Simulation

### 5.1 Data Cleaning & Causal Features (`src/mibot/data/cleaning.py`)
- `clean_ohlcv()` drops null/corrupt OHLC rows, removes duplicate timestamps, drops non-positive prices, and clips negative volume/spread to `0.0`, returning a `CleaningReport`.
- `add_baseline_features()` adds UTC forex session labels (`asian`, `london`, `overlap`, `new_york`), returns, causal Wilder ATR, fast/slow EMAs, and `trend_regime` (`1`, `-1`, `0`).
- `align_higher_timeframe()` shifts higher-timeframe timestamps forward by `duration(timeframe)` (`available_utc = timestamp_utc + duration`) before running backward `merge_asof`. A `D1` candle stamped `2026-12-14 00:00 UTC` therefore becomes visible to `H1` bars only from `2026-12-15 00:00 UTC` onward.

### 5.2 Multi-Strategy Library & Conservative Backtester (`src/mibot/signals/`, `src/mibot/backtest/`)
- `EMAATRTrendStrategy` (`baseline.py`) emits `Signal` recommendations on fast/slow EMA crossovers with ATR-scaled stop-loss and take-profit levels and optional session or HTF trend filters.
- `MeanReversionStrategy` (`mean_reversion.py`) fades RSI extremes strictly within sideways market regimes.
- `VolatilityBreakoutStrategy` (`breakout.py`) breaks causal `shift(1)` N-bar Donchian highs/lows gated by `volatility_ratio`, active sessions, and optional HTF alignment.
- `MomentumPullbackStrategy` (`momentum.py`) enters ADX-confirmed pullbacks resuming past the fast EMA with structural bias, bar cooldown, and optional HTF filtering.
- `LiquiditySweepStrategy` (`liquidity_sweep.py`) detects causal swing high/low stop sweeps confirmed by rejection-candle geometry, bar cooldown, and optional HTF trend alignment.
- `benchmark_strategies.py` (`mibot-strategies`) compares all 5 archetypes chronologically (`75%` eval / `25%` untouched holdout) across `--timeframe H1` or `H4` with `n_trials=5` DSR penalties and `1.0x`/`1.5x`/`2.0x` cost stress.
- `run_backtest()` executes signals generated on bar `i` close at **bar `i + 1` open** (eliminating same-bar look-ahead), models half-spread and slippage on fills, sizes positions from fixed `risk_per_trade_pct`, and resolves simultaneous intrabar SL/TP hits conservatively in favor of **stop-loss**.
- `trades_to_journal_df()` exports `BacktestTrade` records directly into the canonical 24-column Trader Journal schema so simulated trades flow into `validate_journal()` alongside live and paper trades.

## 6. Journal Mistake Analytics & Purged Walk-Forward ML

### 6.1 Trader Journal Analytics & Market Enrichment (`src/mibot/journal/analytics.py`)
- `import_journal_files()` merges multiple live, paper, and backtest journal CSVs while deduplicating `trade_id`.
- `analyze_journal()` merges manual `mistake_tags` with deterministic rule flags from `detect_rule_mistakes()` to quantify clean vs. mistake-trade `avg_r`, `total_pnl`, `r_gap_clean_vs_mistake`, and breakdowns by mistake tag, session, and emotional state.
- `enrich_journal_with_market_context()` joins each trade's `entry_time_utc` against strictly closed OHLCV bars (`timestamp_utc + duration(timeframe)`) per symbol via backward `merge_asof`.
- `src/mibot/journal/mistake_priors.py` (`build_trader_mistake_profile`, `calibrate_mistake_profile_from_files`, `TraderMistakeProfile`, `MistakeRiskRule`, `format_mistake_profile`) converts validated and market-enriched journal outcomes into empirical session, emotional-state, and counter-trend risk multipliers (`1.0x`, `0.5x`, `0.0x`) and explicit condition blocks printed automatically by `analyze_journal.py` and enforceable inside `RiskManager`, `run_backtest.py --journal-files`, and `run_paper.py --journal-files` (calibrated strictly from prior journal history to prevent leakage).

### 6.2 Causal ML Features, Triple-Barrier Labels & Purged Walk-Forward (`src/mibot/ml/`, `src/mibot/signals/ml_strategy.py`)
- `build_ml_features()` produces 25 strictly causal features (`ML_FEATURE_COLUMNS`): multi-horizon returns, rolling log-return volatility, ATR percentage, ATR-normalized EMA spread, Wilder RSI-14, candle body/wick ratios, cyclical UTC hour encodings, forex session flags, Wilder `adx_14`, `volatility_ratio`, `structure_bias`, swing distances, and liquidity sweeps (`sweep_high`/`sweep_low`), plus optional `HTF_FEATURE_COLUMNS` (`htf_trend_regime`, `htf_return_1`).
- `compute_ev_threshold()` aligns signal probability cutoffs to reward-to-risk and target expected R-multiple (`(1 + min_expected_r) / (1 + TP/SL)`).
- `build_triple_barrier_labels()` evaluates next-bar-open ATR barriers over `horizon_bars` with conservative SL-first tie-breaking and `NaN` masking on right-censored tail bars.
- `generate_walk_forward_splits()` and `train_walk_forward()` enforce a `purge_gap` (default `horizon_bars`) between expanding training windows and out-of-sample test folds, using `LGBMClassifier` when `lightgbm` is installed or scikit-learn `HistGradientBoostingClassifier` out of the box.
- `PrecomputedProbabilityStrategy` evaluates strictly out-of-sample walk-forward probabilities in `train_model.py` and `benchmark_pairs.py`, while `MLSignalStrategy` and `TrainedMetaFilterStrategy` wrap saved/loaded `TrainedSignalModel` artifacts (`benchmark_meta.py --save-model-dir`) for live/paper replay (`run_paper.py --meta-model-dir`, `run_live_paper.py --meta-model-dir`).
- `build_meta_dataset()`, `train_meta_walk_forward()`, and `MetaFilteredStrategy` implement López de Prado's meta-labeling with strict bar-index purging (`max_train_bar_index + purge_bars < min_test_bar_index`) so primary strategies propose direction and the meta-model filters setup quality. `MetaLabelConfig.model_type` defaults to `"auto"` (selecting standardized L2 `LogisticRegression` when `N < 150` and adaptive-leaf LightGBM/HGB at larger sample sizes), while `train_pooled_meta_walk_forward()` (`PooledMetaWalkForwardResult`) pools setups chronologically across multiple currency pairs with strict UTC timestamp horizon purging.

## 7. Resilience, Governance & Overfitting Safeguards

### 7.1 Market Structure & Regime Detection (`src/mibot/intelligence/`)
- `detect_market_structure()` confirms swing highs/lows causally (`swing_window` bars after the pivot), tracks `structure_bias` (`+1` HH+HL, `-1` LH+LL, `0` neutral), liquidity sweeps (`sweep_high`, `sweep_low`), Wilder `adx_14`, and `volatility_ratio`.
- `classify_market_regime()` assigns each bar to one of six states (`strong_uptrend`, `strong_downtrend`, `sideways`, `high_volatility`, `low_liquidity`, `abnormal_activity`) with exposure scales (`0.0`, `0.5`, `1.0`).

### 7.2 Independent Risk Veto, Currency Exposure & News Blackouts (`src/mibot/risk/`, `src/mibot/events/`)
- `EconomicCalendar` parses forex base/quote currencies (`parse_forex_currencies`) and enforces configurable pre/post announcement blackout windows around high-impact events. Local event CSVs live under `data/events/`, and `run_backtest.py` supports `--calendar-file` alongside `--enable-risk-gate` (classifying `market_regime` and activating `RiskManager` inside `BacktestConfig`).
- `decompose_currency_exposure()` aggregates net risk across individual currencies (e.g., catching overlapping USD exposure across long `EURUSD`, long `GBPUSD`, and short `USDJPY`).
- `RiskManager.evaluate_signal()` exercises independent veto authority over rule and ML signals: enforcing kill switch, daily/weekly/drawdown caps, open-position limits, spread ceilings, minimum R:R, anti-martingale caps, regime blocks, news blackouts, `TraderMistakeProfile` session/emotion/counter-trend blocks and scaling (`1.0x`/`0.5x`/`0.0x`), and per-currency exposure limits.

### 7.3 Strategy Selector, Explainability & Backtest Stress Testing (`src/mibot/signals/selector.py`, `src/mibot/backtest/metrics.py`)
- `StrategySelector` routes regimes to eligible strategies (`VolatilityBreakoutStrategy` for `HIGH_VOLATILITY`, `MLSignalStrategy` or `MomentumPullbackStrategy` or `EMAATRTrendStrategy` for strong trends, `MeanReversionStrategy` for `SIDEWAYS`), enforces `NO_TRADE` during unsafe regimes, and logs `DecisionAuditRecord` JSONL trails.
- `run_backtest()` reports gross vs. net PnL (including spread, slippage, and optional commission), `sortino_ratio`, `recovery_factor`, `deflated_sharpe_ratio`, and `rejected_signals`; `run_cost_stress_test()` re-evaluates performance under `1.0x`, `1.5x`, and `2.0x` costs, while `run_portfolio_backtest()` (`run_portfolio_backtest.py`, `mibot-portfolio`) simulates multiple pairs on shared equity enforcing cross-currency exposure limits alongside Combinatorially Symmetric Cross-Validation (`compute_pbo()`).

### 7.4 Operational Health, Drift Monitoring, Readiness Gate & Paper Runner (`src/mibot/monitoring/`, `src/mibot/paper/`)
- `evaluate_system_health()` monitors feed freshness, heartbeat age, broker connectivity, position reconciliation mismatches, and consecutive errors; critical failures trigger a safe kill switch (`halt_and_notify_operator`) that blocks new entries without blindly liquidating active positions.
- `evaluate_performance_drift()` evaluates rolling expectancy, win rate, profit factor, drawdown, and slippage, scaling risk to `0.5x` (`WARNING`) or suspending new entries (`SUSPEND`, `0.0x`) on sustained degradation.
- `evaluate_live_readiness()` enforces an explicit GO / NO-GO promotion checklist (minimum paper trades, expectancy, profit factor, max drawdown, Deflated Sharpe Ratio, 2× cost stress survival, and healthy operational/drift status).
- `PaperTradingEngine` (`run_paper.py`) replays bars through regime classification, `StrategySelector`, `RiskManager`, and health/drift gates, persisting `PaperAccountState` JSON (with per-symbol bar tracking), JSONL `DecisionAuditRecord` logs, and `source_type="paper"` journal CSVs.
- `run_live_paper_cycle()` (`run_live_paper.py`, `mibot-live-paper`) polls closed MT5 demo bars across pairs (dropping the still-forming bar), updates `PaperAccountState`, and refreshes the HTML oversight dashboard.
- `MT5ExecutionEngine` (`src/mibot/execution/engine.py`) enforces `dry_run=True`, `require_human_approval=True`, duplicate-order idempotency keys, mandatory `ReadinessGateResult.go_for_pilot` gating, slippage tracking, bounded retries, broker position reconciliation, and safe kill-switch halting.
- `AlertDispatcher` and `GovernanceChangeGuard` (`src/mibot/monitoring/alerts.py`) emit structured JSONL operational alerts and detect SHA-256 configuration changes requiring revalidation.

### 7.5 Human Oversight Dashboard (`src/mibot/dashboard/`, `build_dashboard.py`)
- `build_dashboard_payload()` aggregates `PaperAccountState` JSON, JSONL `DecisionAuditRecord` logs, trader/paper journals, currency exposure, drift status, and live-readiness results into a shared JSON-safe `DashboardPayload`.
- `render_dashboard_html()` generates a zero-dependency, self-contained HTML5 oversight report (with inline SVG equity curve, regime bars, currency exposure gauges, mistake-cost table, and HTML-escaped decision audit trail). An optional Streamlit UI is available in `src/mibot/dashboard/app.py`.

### 7.6 Read-Only AI Trader Intelligence Collector (ATIC) & Central Ingestion (`src/mibot/atic/`, `src/mibot/atic_server/`)
- `src/mibot/atic/` provides a strictly read-only local collector (`ATICMT5Collector` with `poll_with_reconnect()` for live/historical MT5 deals, `import_journal_csv()`, `import_backtest_csv()` with strict PII allowlisting), durable bounded 11-table SQLite storage (`ATICDatabase` with `max_sync_queue_size` and `prune_acked_sync_items()`), device-salted anonymous IDs and granular opt-in consent (`ConsentManager`, `shared_training` disabled by default), deal-to-position partial-close reconciliation (`reconcile_deals_to_positions()`), canonical 24-column journal export (`export_positions_to_journal_df()`), offline-queued sync (`SyncClient`, `run_atic.py` / `mibot-atic`), a 5-tab read-only Tkinter Desktop GUI (`ATICGuiController`, `ATICDesktopApp`, `run_atic_gui.py` / `mibot-atic-gui`), and Phase 7 pilot verification (`run_soak_test()`, `run_offline_online_sync_drill()`, `evaluate_atic_pilot_readiness()`, `run_atic_pilot.py` / `mibot-atic-pilot`) alongside reproducible Windows packaging (`packaging/atic_windows.spec`, `scripts/package_atic_windows.py`).
- `src/mibot/atic_server/` provides the FastAPI central ingestion platform (`create_atic_app()`, `run_atic_server.py` / `mibot-atic-server`) with SHA-256 hashed per-installation API keys (`X-API-Key` constant-time checks), authoritative server-side consent enforcement (`403` when `shared_training` is not granted), 500-record/2 MB batch guardrails, `(trader_id, record_id)` deduplication, privacy export/deletion endpoints, versioned Parquet dataset snapshots (`export_versioned_parquet()`), and the central AI dataset preparation pipeline (`prepare_atic_training_dataset()` / `--prepare-dataset`) which reconstructs validated journal records, isolates backtests, attaches leak-free closed-bar market context (`mkt_*`), computes `trader_sample_weight`, assigns deterministic `trader_group_fold` splits, and derives `mistake_profile.json` + SHA-256 manifests.

## 8. Resolution of Initial `CHANGELOG.md` Gaps

- **Missing files recreated:** `collect_data.py`, `trade_journal_template.csv`, and Git repository configuration are restored under a clean `src/mibot/` package.
- **Parquet vs. CSV mismatch resolved:** Storage uses `auto` mode—writing Parquet when `pyarrow`/`fastparquet` is present and falling back to CSV cleanly otherwise.
- `MT5Collector` accepts an injectable `mt5_client` and lazy-loads `MetaTrader5`, allowing full offline verification of normalization, quality auditing, storage, journal rules, and CLI behavior.
