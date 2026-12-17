# MiBot — AI Trading Model

Modular Python foundation for multi-asset market data collection, data quality auditing, trader journal mistake analysis, and signals-only strategy research (forex first, no automated order execution).

## Quickstart

1. **Install dependencies** (in a virtual environment):
   ```powershell
   pip install -e ".[all]"
   ```
   Or install directly from `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```
   > Note: `MetaTrader5` requires Windows and a local MetaTrader 5 terminal. Offline validation, journal checks, and unit tests run without MT5 or `pyarrow`.

2. **Configure environment variables** (optional if MT5 terminal is already logged in):
   Copy `.env.example` to `.env` and fill in `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, and `MT5_TERMINAL_PATH` as needed. Never commit `.env`.

3. **Preview or run data collection**:
   ```powershell
   python collect_data.py --dry-run
   python collect_data.py --symbols EURUSD GBPUSD USDJPY --timeframes H1 D1 --bars 5000
   ```
   Validate an existing canonical CSV or Parquet file:
   ```powershell
   python collect_data.py --validate-file path\to\EURUSD_H1.csv
   ```

4. **Clean data and run the baseline backtest**:
   ```powershell
   python run_backtest.py --data-file data\raw\forex\EURUSD_H1.csv --export-journal data\journal\baseline_eurusd_h1.csv
   ```
   Optional flags include `--htf-file` (for zero-look-ahead D1 trend filtering), `--calendar-file` (economic news blackout filtering from `data/events/`), `--enable-risk-gate` (enforce `RiskManager` and regime limits in backtests), `--journal-files` (calibrate `TraderMistakeProfile` risk multipliers/blocks from prior journals), `--save-processed`, `--fast-ema`, `--slow-ema`, `--risk-pct`, `--spread-pips`, and `--slippage-pips`.

5. **Analyze trader journal mistakes and market context** (or collect read-only MT5 deals via **ATIC**):
   ```powershell
   python run_atic.py setup --grant-local
   python run_atic.py collect-history --days 90
   python run_atic.py export-journal --output data\journal\atic_reconciled.csv
   python analyze_journal.py --files data\journal\sample_trades.csv --ohlcv-file data\raw\forex\EURUSD_H1.csv
   ```
   Copy `trade_journal_template.csv` into `data/journal/` to log live, paper, or backtested trades using the 24-column canonical schema, or run the ATIC ingestion API (`python run_atic_server.py`) for multi-trader opt-in collection.

6. **Train a purged walk-forward ML signal model and compare against baseline**:
   ```powershell
   python train_model.py --data-file data\raw\forex\EURUSD_H1.parquet --htf-file data\raw\forex\EURUSD_D1.parquet --min-expected-r 0.15 --output-dir models\eurusd_h1
   ```
   Run the multi-pair out-of-sample benchmark (`EURUSD`, `GBPUSD`, `USDJPY`):
   ```powershell
   python benchmark_strategies.py --output-json reports\strategy_benchmark.json
   python benchmark_strategies.py --timeframe H4 --output-json reports\strategy_benchmark_h4.json
   python benchmark_pairs.py --output-json reports\multi_pair_benchmark.json
   python benchmark_meta.py --output-json reports\meta_benchmark.json
   python benchmark_meta.py --pooled --output-json reports\meta_pooled_benchmark.json
   python benchmark_meta.py --timeframe H4 --pooled --output-json reports\meta_pooled_h4.json
   ```
   (`benchmark_meta.py` accepts `--model-type {auto,logistic,gbdt}`, `--timeframe`, and `--save-model-dir`; `benchmark_strategies.py` evaluates Trend, Mean Reversion, Breakout, Momentum, and Liquidity Sweep with an untouched 25% holdout and `2.0x` cost stress.)
   Run the shared-equity multi-pair portfolio backtest & CSCV PBO audit:
   ```powershell
   python run_portfolio_backtest.py --timeframe H4 --strategy h4_mixed --output-json reports\portfolio_h4_mixed.json
   ```

7. **Run signals-only paper trading replay, live MT5 closed-bar polling, and check live-pilot readiness**:
   ```powershell
   python run_paper.py --data-file data\raw\forex\EURUSD_H1.csv --state-file data\paper\state.json --audit-log data\paper\decisions.jsonl --export-journal data\paper\paper_trades.csv --check-readiness
   python run_live_paper.py --once --timeframe H4 --symbols EURUSD GBPUSD USDJPY --enable-breakout
   ```
   Optional flags include `--htf-file`, `--model-dir`, `--meta-model-dir`, `--enable-breakout`, `--enable-momentum`, `--enable-liquidity-sweep`, `--calendar-file`, and `--journal-files`.

8. **Generate the self-contained HTML oversight dashboard**:
   ```powershell
   python build_dashboard.py --state-file data\paper\state.json --audit-log data\paper\decisions.jsonl --journal-files data\paper\paper_trades.csv
   ```
   (Optional interactive mode if `streamlit` is installed: `streamlit run src/mibot/dashboard/app.py`.)

9. **Run the test suite**:
   ```powershell
   python -m unittest discover -s tests -v
   ```

## Documentation

- [Architecture Specification](docs/ARCHITECTURE.md)
- [Project Change Log](CHANGELOG.md)
