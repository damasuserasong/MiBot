# Change Log: AI Trading Model

## 2026-12-18: MiBot & ATIC Static Web Portal (`site/`), Unified Brand Guidelines (v1.1), API Root Page & Release ZIP Packaging

**Done**
- Reconciled Brand Identity v1.0 and Brand Guidelines v0.2 into [docs/BRAND_GUIDELINES.md](docs/BRAND_GUIDELINES.md) (v1.1) and copied the unaltered supplied MiBot and ATIC logos into `site/assets/logos/`.
- Built zero-dependency, WCAG AA static web portal (`site/brand-tokens.css`, `site/styles.css`, `site/app.js`, `site/index.html`, `site/download.html`, `site/docs.html`) featuring live Render API status checking, theme switching (light/dark), copyable PowerShell checksum/CLI blocks, searchable documentation, and GitHub Releases download flow.
- Added a branded HTML root `/` page and read-only `GET`/`OPTIONS` `CORSMiddleware` to `src/mibot/atic_server/app.py`, plus the `mibot-portal` static site definition in `render.yaml`.
- Added `--zip` (`build_release_zip()`) to `scripts/package_atic_windows.py` producing `MiBot-ATIC-<version>-win64.zip` + `.sha256` for GitHub Releases.
- Added automated verification tests in `tests/test_portal_and_api_root.py`.

**Next**
- Commit & push to `main`, create the `mibot-portal` Render Static Site, and upload `dist/MiBot-ATIC-0.1.0-win64.zip` + `.sha256` to a `v0.1.0` GitHub Release.

## 2026-12-18: Deployment & Trader Onboarding Package (Invite Registration, Docker/PaaS, Inno Setup)

**Done**
- Added frozen-executable per-user data path resolution (`default_atic_data_dir()` in `src/mibot/atic/privacy.py` -> `%LOCALAPPDATA%\MiBot-ATIC\data` when packaged) and one-click Invite-Code registration (`register_agent_with_server()` in `src/mibot/atic/sync.py`, `ATICGuiController.register_with_invite_code()` + `Register Device` button in `src/mibot/atic/gui.py`, `--invite-code` in `src/mibot/atic/cli.py`).
- Added cloud-ready environment defaults (`build_server_parser()` honoring `PORT`, `ATIC_HOST`, `ATIC_DB_PATH` in `src/mibot/atic_server/app.py`) plus `Dockerfile`, `.dockerignore`, `render.yaml`, and `railway.toml`.
- Added Windows Inno Setup 6 installer script (`packaging/atic_installer.iss`) and wired `--build-installer` into `scripts/package_atic_windows.py`.
- Added `docs/DEPLOYMENT.md` covering 3-tier deployment (Standalone Trader Edge, Cloud Ingestion API, Private MiBot Core) and updated `README.md` and `docs/ATIC_USER_GUIDE.md`.
- Added end-to-end tests in `tests/test_atic_deployment_and_onboarding.py`.

**Next**
- Build `MiBot-ATIC.exe` (or `MiBot-ATIC-Setup-0.1.0.exe`) via `scripts/package_atic_windows.py --mode pyinstaller` when distributing to traders, deploy Tier 2 via Render/Railway/Docker with `ATIC_ADMIN_REGISTRATION_KEY`, and accumulate forward demo data on Tier 3.

## 2026-12-17: ATIC Phase 7 — Resilience Hardening, Demo Soak Testing, Pilot Readiness Gate, and Windows Packaging

**Done**
- Hardened bounded sync queue & MT5 resilience:
  - Added configurable `max_sync_queue_size` (default `10_000`) and `prune_acked_sync_items()` in `src/mibot/atic/database.py` so sync queue bounds never crash local collection.
  - Added `ATICMT5Collector.poll_with_reconnect()` (`src/mibot/atic/mt5_collector.py`) and wired it into `run_atic.py watch` (`src/mibot/atic/cli.py`).
- Implemented ATIC Phase 7 soak testing, offline/online recovery drill, and Section 18 readiness gate (`src/mibot/atic/soak.py`, `pilot_gate.py`, `pilot_cli.py`, root `run_atic_pilot.py`, `mibot-atic-pilot`):
  - `run_soak_test()` runs multi-cycle read-only MT5 polling with reconnect recovery and queue-bound tracking.
  - `run_offline_online_sync_drill()` verifies live FastAPI sync -> outage retention -> server restart drain -> duplicate re-upload rejection end-to-end.
  - `evaluate_atic_pilot_readiness()` and `render_pilot_report_markdown()` enforce all 5 Section 18 Acceptance Criteria groups (`Safety & Operation`, `Privacy & Security`, `Data Integrity`, `Synchronization`, `Collection`).
- Implemented reproducible Windows packaging (`packaging/atic_windows.spec`, `scripts/package_atic_windows.py`, `packaging = ["pyinstaller>=6.10"]` in `pyproject.toml`) supporting both zero-dependency `portable` `.bat` bundles and `pyinstaller` executables with pre-build read-only checks and `SHA256SUMS.txt` manifests.
- Added comprehensive Phase 7 tests in `tests/test_atic_phase7_pilot.py` and updated `README.md`, `docs/ARCHITECTURE.md`, and `docs/ATIC_USER_GUIDE.md`.

**Next**
- Populate real human trader journals (`data/journal/`) and economic calendars (`data/events/`), run extended multi-day MetaQuotes-Demo collection + paper forward accumulation (`run_live_paper.py`), and review readiness outputs before any supervised live pilot.

## 2026-12-17: ATIC Desktop GUI (Phase 4), Central AI Dataset Preparation (Phase 6), and README overhaul

**Done**
- Implemented ATIC Phase 4 read-only Desktop GUI (`src/mibot/atic/gui.py`, `ATICGuiController`, `ATICDesktopApp`, root `run_atic_gui.py`, `mibot-atic-gui`) with 5 operational tabs (`Overview & Accounts`, `Collection & Positions`, `Journal & Backtest Import`, `Privacy, Consent & Sync`, `Diagnostics & Logs`) and extended `ATICDatabase` with `fetch_accounts()`, `fetch_recent_logs()`, and `fetch_sync_queue_summary()`.
- Implemented ATIC Phase 6 Central AI Dataset Preparation (`src/mibot/atic_server/dataset_prep.py`, `PreparedDatasetSummary`, `prepare_atic_training_dataset()`) and wired `--prepare-dataset` / `--prepare-output` / `--ohlcv-dir` / `--timeframe` / `--include-backtests` into `run_atic_server.py`:
  - Reconstructs canonical 24-column MiBot journals from snapshot `trade_event` partial closes and `journal` rows while isolating simulated backtests by default.
  - Enriches closed-bar market context via `enrich_journal_with_market_context()`, computes `trader_sample_weight`, assigns leak-free `trader_group_fold` splits, and writes `prepared_trades.parquet`, `mistake_profile.json`, and SHA-256 `prep_manifest.json`.
- Fixed missing-symbol edge case in `enrich_journal_with_market_context()` (`src/mibot/journal/analytics.py`) so all requested market feature columns receive `pd.NA` cleanly.
- Updated `pyproject.toml` (`atic` optional extra + `mibot-atic-gui` script) and `requirements.txt`.
- Rewrote `README.md` to clearly define **MiBot** vs. **ATIC**, their functions, uses, current project stage, safety/privacy boundaries, and full workflow/CLI documentation; updated `docs/ARCHITECTURE.md`.
- Added unit/integration tests in `tests/test_atic_dataset_and_gui.py`.

**Next**
- Populate real human trader journals (`data/journal/`) and economic calendars (`data/events/`), run ATIC collection against active demo/live history, and accumulate forward paper-trading cycles (`run_live_paper.py`) ahead of ATIC Phase 7 soak testing and packaging.

## 2026-12-17: Read-only ATIC local collector, deal-to-position reconciler, and FastAPI ingestion platform

**Done**
- Built local read-only ATIC subsystem (`src/mibot/atic/`, root `run_atic.py`, `mibot-atic`):
  - Strictly read-only `ATICMT5Collector` with resumable checkpoints, non-trade deal filtering, and zero trading methods.
  - 11-table WAL-mode SQLite schema (`ATICDatabase`) keeping immutable `raw_source_events` separate from `trade_events`, reconciled `positions`, `trader_journals`, `backtest_runs`/`backtest_trades`, `consent_records`, `collection_checkpoints`, and durable `sync_queue`.
  - Privacy & granular consent (`ConsentManager`, device-salted anonymous `trader_id`, pseudonymous `account_id`, `shared_training` disabled by default) plus PII-dropping CSV journal/backtest importers (`importers.py`).
  - Partial-close-aware `reconcile_deals_to_positions()` and canonical 24-column MiBot journal exporter (`export_positions_to_journal_df()`), plus offline-resilient `SyncClient`.
- Built central authenticated ingestion service (`src/mibot/atic_server/`, root `run_atic_server.py`, `mibot-atic-server`) with FastAPI endpoints (`/health`, `/v1/stats`, `/v1/agents/register`, `/v1/agents/heartbeat`, `/v1/consent/update`, batch ingest routes, `/v1/privacy/export`, `/v1/privacy/deletion`, `DELETE /v1/trader/me`), SHA-256 per-installation API keys, authoritative server-side consent enforcement, 500-record / 2 MB limits, `(trader_id, record_id)` deduplication, and `export_versioned_parquet()`.
- Added unit and live-uvicorn integration tests in `tests/test_atic_local.py` and `tests/test_atic_server_and_sync.py`, ignored `data/atic/*` and `*.db`, and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Import/collect real trading history or journals via `run_atic.py` and review exported reconciled trades alongside economic calendars (`data/events/`).

## 2026-12-17: Portfolio backtester, CSCV PBO, live MT5 paper polling, dry-run execution gateway, and governance alerts

**Done**
- Added `TrainedMetaFilterStrategy` (`src/mibot/signals/ml_strategy.py`), `--save-model-dir` in `benchmark_meta.py`, and `--htf-file` / `--enable-breakout` / `--enable-momentum` / `--enable-liquidity-sweep` / `--meta-model-dir` in `run_paper.py`.
- Built shared-equity multi-pair portfolio backtesting (`src/mibot/backtest/portfolio.py`, `portfolio_cli.py`, root `run_portfolio_backtest.py`, `mibot-portfolio`) enforcing cross-pair `decompose_currency_exposure()` limits, plus CSCV Probability of Backtest Overfitting (`src/mibot/backtest/pbo.py`).
- Added live MT5 closed-bar polling runner (`src/mibot/paper/live_mt5.py`, root `run_live_paper.py`, `mibot-live-paper`) and per-symbol idempotent tracking (`PaperAccountState.last_processed_by_symbol`).
- Implemented approval-gated, dry-run-default `MT5ExecutionEngine` (`src/mibot/execution/engine.py`) with `ReadinessGateResult` enforcement, idempotency keys, slippage checks, bounded retries, position reconciliation, and safe kill-switch halting.
- Implemented operational alerts and SHA-256 governance change-control (`src/mibot/monitoring/alerts.py`: `AlertDispatcher`, `GovernanceChangeGuard`).
- Added `tests/test_portfolio_and_pbo.py` and `tests/test_live_and_execution.py` and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Import real human trader journals into `data/journal/` and economic calendar CSVs into `data/events/` (Step 2) when ready, and accumulate forward-test trades on MetaQuotes-Demo via `run_live_paper.py` before any live pilot consideration.

## 2026-12-17: H4 timeframe research, LiquiditySweepStrategy, and OOS holdout splits

**Done**
- Collected and validated `10,000` live MetaQuotes-Demo MT5 `H4` bars (~6.4 years) each for `EURUSD`, `GBPUSD`, and `USDJPY` (`data/raw/forex/{EURUSD,GBPUSD,USDJPY}_H4.parquet`).
- Added `LiquiditySweepStrategy` (`src/mibot/signals/liquidity_sweep.py`) targeting causal swing high/low liquidity sweeps with rejection-candle confirmation, cooldown, and optional `D1` trend alignment.
- Added `--timeframe` (`H1`/`H4`) and `liquidity_sweep_htf` support to `benchmark_strategies.py` (`mibot-strategies`) and `benchmark_meta.py` (`mibot-meta`), including chronological early-OOS (`75%`) vs. late-OOS holdout (`25%`) reporting inside `_evaluate_pair_oos_slice()`.
- Added `tests/test_liquidity_sweep.py` and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Promote whichever `(pair, timeframe, strategy)` setup holds positive net expectancy and `2.0x` cost-stress survival across both eval and untouched holdout slices.

## 2026-12-17: Multi-strategy expansion (Breakout & Momentum) and holdout benchmark

**Done**
- Added `VolatilityBreakoutStrategy` (`src/mibot/signals/breakout.py`) using strictly causal `shift(1)` Donchian channel breakouts gated by `volatility_ratio`, active trading sessions, and optional HTF alignment.
- Added `MomentumPullbackStrategy` (`src/mibot/signals/momentum.py`) entering ADX-confirmed pullbacks resuming past fast EMA with structural bias, cooldown bars, and optional HTF filtering.
- Exported both strategies in `src/mibot/signals/__init__.py` and wired optional `breakout_strategy` / `momentum_strategy` routing into `StrategySelector` and `PaperTradingEngine`.
- Added 4-strategy evaluation + untouched 25% holdout + `2.0x` cost-stress benchmark (`src/mibot/backtest/strategy_benchmark.py`, root `benchmark_strategies.py`, `mibot-strategies` in `pyproject.toml`).
- Added `tests/test_breakout_and_momentum.py` and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Review live 25,000-bar eval vs. holdout results across `EURUSD`, `GBPUSD`, and `USDJPY`, refine primary parameters or promote surviving setups into `StrategySelector` / meta-labeling.

## 2026-12-17: Wire TraderMistakeProfile into RiskManager, StrategySelector, backtests, and paper trading

**Done**
- Updated `RiskManager` (`src/mibot/risk/engine.py`) to accept an optional `TraderMistakeProfile` and enforce session, emotion-state, and counter-trend risk multipliers (`1.0x` allow, `0.5x` reduce, `0.0x` hard veto with `mistake_profile_blocked` reason) prior to currency-exposure checks.
- Updated `StrategySelector.evaluate_bar()` (`src/mibot/signals/selector.py`) and `run_backtest()` (`src/mibot/backtest/engine.py`) to pass bar session labels and trend alignment (`is_counter_trend`) to `RiskManager.evaluate_signal()`.
- Added `calibrate_mistake_profile_from_files()` in `src/mibot/journal/mistake_priors.py` and wired `--journal-files` into both `run_backtest.py` (`src/mibot/backtest/cli.py`) and `run_paper.py` (`src/mibot/paper/cli.py`).
- Added unit tests in `tests/test_mistake_priors.py` and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Populate real human trader journals in `data/journal/` and economic calendar CSVs in `data/events/`, then benchmark and tune primary strategies (including Breakout and Momentum) across the 25,000-bar datasets.

## 2026-12-17: Small-N & pooled meta-labeling, trader mistake risk profile, and backtest calendar/risk gate

**Done**
- Upgraded `src/mibot/ml/meta_label.py` and `src/mibot/ml/meta_cli.py` with `MetaLabelConfig.model_type` (`auto` selects standardized L2 `LogisticRegression` for `N < 150` and adaptive-leaf LightGBM/HGB for larger samples), shared fold evaluation helpers, and `train_pooled_meta_walk_forward()` (`PooledMetaWalkForwardResult`) pooling setups across pairs with strict UTC timestamp horizon purging (`--pooled`, `--model-type`).
- Collected deeper live MetaQuotes-Demo MT5 history (`25,000` `H1` bars each for `EURUSD`, `GBPUSD`, `USDJPY`; `2,500` `D1` bars for `GBPUSD` and `USDJPY`; `5,000` `D1` bars for `EURUSD`) and validated all 6 Parquet datasets.
- Added `src/mibot/journal/mistake_priors.py` (`MistakeRiskRule`, `TraderMistakeProfile`, `build_trader_mistake_profile`, `format_mistake_profile`) and wired it into `src/mibot/journal/cli.py` (`analyze_journal.py`) to derive empirical session, emotion, and counter-trend risk multipliers and condition blocks from historical journals.
- Integrated `--calendar-file` and `--enable-risk-gate` into `src/mibot/backtest/cli.py` (`run_backtest.py`), added standalone `EconomicCalendar.check_blackout()` support in `src/mibot/backtest/engine.py`, created `data/events/.gitkeep`, and updated `.gitignore`.
- Expanded `tests/test_meta_labeling.py`, added `tests/test_mistake_priors.py`, and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Import real human trader journal CSVs into `data/journal/` alongside `data/events/` economic calendars and review pooled meta-labeling + mistake-profile behavior before promoting into `StrategySelector` / `PaperTradingEngine`.

## 2026-12-17: Meta-labeling trade-quality filter and live benchmark

**Done**
- Added `src/mibot/ml/meta_label.py` (`build_meta_dataset`, `train_meta_walk_forward`, `MetaLabelConfig`, `MetaFoldMetrics`, `MetaWalkForwardResult`) implementing López de Prado's meta-labeling with strict bar-index purging (`max_train_bar_index + purge_bars < min_test_bar_index`).
- Added `MetaFilteredStrategy` in `src/mibot/signals/ml_strategy.py` to gate primary strategy setups using strictly out-of-sample meta-model probabilities.
- Added `src/mibot/ml/meta_cli.py` and root `benchmark_meta.py` (`mibot-meta` in `pyproject.toml`) comparing unfiltered vs. meta-filtered `EMAATRTrendStrategy` and `MeanReversionStrategy` across `EURUSD`, `GBPUSD`, and `USDJPY`.
- Added `tests/test_meta_labeling.py` and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Review live meta-labeling vs. unfiltered benchmark results and decide whether to promote meta-filtered setups into `StrategySelector` or integrate trader journal mistake labels next.

## 2026-12-17: Structural ML features, EV thresholding, strictly-OOS evaluation, and multi-pair benchmark

**Done**
- Expanded `ML_FEATURE_COLUMNS` in `src/mibot/ml/features.py` from 18 to 25 causal features by adding market structure & regime indicators (`adx_14`, `volatility_ratio`, `structure_bias`, `dist_to_resistance_atr`, `dist_to_support_atr`, `sweep_high`, `sweep_low`) plus optional zero-look-ahead higher-timeframe context (`HTF_FEATURE_COLUMNS`).
- Added `compute_ev_threshold()` and `ModelConfig.min_expected_r` so calibrated 2:1 R:R classifiers evaluate at realistic expectancy-aligned probability cutoffs rather than fixed 0.55.
- Added strictly out-of-sample `PrecomputedProbabilityStrategy` (single-side and bidirectional `long` + `short`) in `src/mibot/signals/ml_strategy.py` and updated `train_model.py` (`--htf-file`, `--side`, `--min-expected-r`) to eliminate in-sample leakage in OOS comparisons.
- Updated `run_paper.py --check-readiness` to run its `2.0x` cost stress check through the full `PaperTradingEngine` (`StrategySelector` + `RiskManager`).
- Added `src/mibot/ml/benchmark.py` and root `benchmark_pairs.py` (`mibot-benchmark` in `pyproject.toml`) to benchmark `EMAATRTrendStrategy`, `MeanReversionStrategy`, bidirectional OOS LightGBM, and governed `PaperTradingEngine` across `EURUSD`, `GBPUSD`, and `USDJPY`.

**Next**
- Tune strategy/regime thresholds or expand trader journal mistake labels based on the live multi-pair benchmark results.

## 2026-12-17: Human oversight dashboard (HTML + Streamlit)

**Done**
- Added `src/mibot/dashboard/data.py` (`DashboardPayload`, `build_dashboard_payload`, `load_audit_jsonl`) aggregating paper state, equity curve points, operational health/drift status, currency exposure, regime distribution, journal mistake attribution, and recent `DecisionAuditRecord` logs.
- Added `src/mibot/dashboard/html_renderer.py` (`render_dashboard_html`) producing a zero-dependency, HTML-escaped self-contained report with an inline SVG equity curve, regime/exposure bars, mistake-cost table, readiness checklist, and audit trail table.
- Added optional Streamlit UI (`src/mibot/dashboard/app.py`), CLI (`src/mibot/dashboard/cli.py`, root `build_dashboard.py`, `mibot-dashboard` in `pyproject.toml`), `.gitignore` (`reports/`), `tests/test_dashboard.py`, and updated `docs/ARCHITECTURE.md` and `README.md`.

**Next**
- Connect MetaTrader 5 (`collect_data.py`), pull live historical data for `EURUSD`, `GBPUSD`, and `USDJPY` (`H1`/`D1`), and review end-to-end backtests, ML walk-forward results, paper trading, and the oversight dashboard on real market data.

## 2026-12-17: System health monitor, drift detector, readiness gate, and paper-trading runner

**Done**
- Added `src/mibot/monitoring/health.py` (`evaluate_system_health`, `HealthStatus`, `SystemSnapshot`, `HealthConfig`) with feed/heartbeat checks and a safe kill-switch policy that halts new entries without blindly closing open positions.
- Added `src/mibot/monitoring/drift.py` (`evaluate_performance_drift`, `DriftStatus`, `DriftThresholds`, `DriftReport`) tracking rolling win rate, expectancy (R), profit factor, drawdown, slippage, and per-symbol/session expectancy with `1.0x`/`0.5x`/`0.0x` risk scaling.
- Added `src/mibot/monitoring/readiness.py` (`evaluate_live_readiness`, `ReadinessCriteria`, `ReadinessGateResult`) implementing an explicit GO / NO-GO checklist for staged live-pilot promotion.
- Added `src/mibot/paper/runner.py`, `src/mibot/paper/cli.py`, and root `run_paper.py` (`mibot-paper` in `pyproject.toml`) combining regime classification, `StrategySelector`, `RiskManager`, and health/drift gates with persistent JSON state, JSONL `DecisionAuditRecord` logs, and `source_type="paper"` journal export.
- Added `tests/test_monitoring.py` and `tests/test_paper_runner.py`, and updated `.gitignore`, `docs/ARCHITECTURE.md`, and `README.md`.

**Next**
- Build the Phase 5B oversight dashboard (Streamlit / FastAPI) to visualize regime states, decision audit logs, drift alerts, equity curves, and trader mistake costs.
- Run live MT5 collection (`collect_data.py`) and evaluate paper-trading + readiness gates on real `EURUSD`, `GBPUSD`, and `USDJPY` data.

## 2026-12-17: Market regime, risk veto engine, news filter, strategy selector, DSR & calibration

**Done**
- Added causal Market Structure & Regime Detection (`src/mibot/intelligence/structure.py`, `regime.py`) with delayed swing pivot confirmation, liquidity sweeps, Wilder ADX, volatility ratio, and 6-state `MarketRegime` classification.
- Added Economic Event / News Blackout Engine (`src/mibot/events/calendar.py` and `economic_calendar_template.csv`) to block affected base/quote currency pairs around scheduled high-impact news.
- Added Independent Risk Management & Currency Exposure Engine (`src/mibot/risk/exposure.py`, `engine.py`) with hard veto authority, net per-currency exposure caps, daily/weekly/drawdown limits, spread ceiling, minimum R:R check, anti-martingale invariant, and kill switch.
- Added `MeanReversionStrategy` (`src/mibot/signals/mean_reversion.py`), regime-aware `StrategySelector` with explicit `NO_TRADE` support and JSONL `DecisionAuditRecord` logging (`src/mibot/signals/selector.py`).
- Upgraded backtesting (`src/mibot/backtest/metrics.py`, `engine.py`, `cli.py`) with gross vs. net PnL, commission modeling, Sortino ratio, recovery factor, Bailey–López de Prado Deflated Sharpe Ratio (DSR), `RiskManager`/`EconomicCalendar` enforcement, and `run_cost_stress_test()`; added `CalibratedClassifierCV` sigmoid calibration in `src/mibot/ml/trainer.py`.
- Added resilience unit tests (`tests/test_intelligence.py`, `tests/test_risk_and_events.py`, `tests/test_selector_and_stress.py`) and updated `docs/ARCHITECTURE.md`.

**Next**
- Pull live MT5 datasets (`EURUSD`, `GBPUSD`, `USDJPY` on `H1`/`D1`), populate `economic_calendar_template.csv` and `trade_journal_template.csv`, and evaluate regime-routed + risk-governed backtests and cost stress tests.
- Build the Phase 5 monitoring dashboard, drift detector, and MT5 demo paper-trading runner.

## 2026-12-17: Trader journal analytics and purged walk-forward ML pipeline

**Done**
- Added `src/mibot/journal/analytics.py`, `src/mibot/journal/cli.py`, and root `analyze_journal.py` for multi-file journal merging, clean-vs-mistake R/PnL attribution, and zero-look-ahead closed-bar market context enrichment.
- Added `src/mibot/ml/features.py` with 18 causal ML features (`ML_FEATURE_COLUMNS`) and conservative next-bar-open triple-barrier labeling (`build_triple_barrier_labels`).
- Added `src/mibot/ml/walk_forward.py`, `src/mibot/ml/trainer.py`, `src/mibot/ml/cli.py`, and root `train_model.py` supporting purged walk-forward validation, `LGBMClassifier` (when installed) with scikit-learn `HistGradientBoostingClassifier` fallback, `joblib` + JSON artifact persistence, optional MLflow logging, and head-to-head OOS backtest comparison.
- Added `src/mibot/signals/ml_strategy.py` (`MLSignalStrategy`) implementing the signals-only `SignalStrategy` contract, updated `pyproject.toml` (`mibot-journal`, `mibot-train`), `.gitignore` (`models/`), `docs/ARCHITECTURE.md`, and `README.md`.

**Next**
- Collect historical MT5 bars (`EURUSD`, `GBPUSD`, `USDJPY` on `H1`/`D1`) and real trader journal logs to benchmark `MLSignalStrategy` against `EMAATRTrendStrategy` on real market data.
- Build the Phase 5 reporting dashboard (Streamlit / FastAPI) and paper-trading runner.

## 2026-12-17: Data cleaning, baseline strategy, and backtesting engine

**Done**
- Added `src/mibot/data/cleaning.py` (`clean_ohlcv`, `classify_forex_session`, `add_baseline_features`, and zero-look-ahead `align_higher_timeframe`).
- Added `src/mibot/signals/baseline.py` (`EMAATRTrendStrategy`) emitting signals-only EMA crossover + ATR stop/target recommendations with optional session and higher-timeframe filters.
- Added `src/mibot/backtest/engine.py`, `src/mibot/backtest/cli.py`, and root `run_backtest.py` with next-bar-open execution, spread/slippage modeling, conservative intrabar SL-before-TP tie-breaking, risk-percentage sizing, and `trades_to_journal_df` export into the Trader Journal schema.
- Updated `pyproject.toml` (`mibot-backtest`), `docs/ARCHITECTURE.md`, `README.md`, and added unit/CLI tests for cleaning, anti-look-ahead alignment, baseline signals, and backtesting.

**Next**
- Collect historical MT5 OHLCV bars for `EURUSD`, `GBPUSD`, and `USDJPY` (`H1` and `D1`) and run baseline backtests across all three pairs.
- Gather real trader journal entries in `data/journal/` and build mistake-driven feature engineering before LightGBM model training.

## 2026-12-17: Recreated missing files and refined architecture

**Done**
- Recreated missing project artifacts (`collect_data.py`, `trade_journal_template.csv`, `.gitignore`, `.env.example`, `pyproject.toml`, `requirements.txt`) and initialized Git.
- Refined project layout into a modular `src/mibot/` package with separate `config`, `data`, `journal`, and `signals` layers.
- Implemented canonical multi-asset OHLCV normalization (`normalize_ohlcv`), structural quality checks (`audit_ohlcv`), and Parquet-first storage with CSV fallback (`save_ohlcv`, `load_ohlcv`).
- Implemented pluggable `MarketDataCollector` and `MT5Collector` with environment-variable credentials and an offline-testable CLI (`--dry-run`, `--validate-file`).
- Implemented trader journal schema validation and deterministic mistake rules (`no_stop_loss`, `oversized_position`, `plan_violation`, `revenge_trade`).
- Added signals-only strategy contracts (`SignalSide`, `Signal`, `SignalStrategy`) with no execution interface, plus `README.md`, `docs/ARCHITECTURE.md`, and automated unit tests.

**Next**
- Install optional runtime packages (`pyarrow`, `MetaTrader5`, `lightgbm`, `backtesting`, `mlflow`, `pytest`) in the target environment and run `collect_data.py` against a live MT5 terminal.
- Populate sample trades from `trade_journal_template.csv` and build the baseline strategy and backtesting module.

## 2026-12-14: Proposed timeline (not yet agreed)

| Period | Work |
|---|---|
| Dec 2026 | Data collection and cleaning |
| Jan 2027 | Baseline strategy and backtesting |
| Feb 2027 | Trader journal import and mistake rules |
| Mar to mid-Apr 2027 | Model training and testing |
| Late Apr 2027 | Dashboard |
| May to Jul 2027 | Paper trading |
| Aug 2027 | Go or no-go on small live trading |

## 2026-12-14: Trader journal

**Done**
- Added requirement: learn from traders' live and backtested trades, including human errors.
- Added `trade_journal_template.csv` for collecting them.

**Next**
- Gather sample trades, then build the importer and mistake checks.

## 2026-12-14: Technology stack recommendation

**Done**
- Recommended stack: Python, MetaTrader 5, pandas/NumPy, Parquet, scikit-learn, LightGBM, backtesting.py, MLflow, Git, pytest.
- For later: Streamlit, FastAPI, PostgreSQL/TimescaleDB, Docker, Windows VPS, ccxt.

**Code changes**
- None.

## 2026-12-14: Forex data collector

**Done**
- Decided: forex first, crypto and stocks later.
- Added `collect_data.py`: pulls EURUSD, GBPUSD and USDJPY (H1 and D1) from MetaTrader 5 into CSV.
- Used a common column format so other markets can be added later.
- Checked Python syntax only. Not yet run against MT5.

**Next**
- Run the collector, then check data quality and build the baseline strategy.

## 2026-12-14: Project kickoff

**Done**
- Recommended a roadmap: data, baseline, model, backtest, paper trade, live.
- Suggested stack: Python, pandas, LightGBM.
- Recommended analysis and signals only at first, with no automated trading.
