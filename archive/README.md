# archive/ — abandoned / experimental files

This folder holds experiment, validation and debugging scripts from development. They are **not part of the main program** and are kept only to record what was explored and what was concluded. The main programs (`main.py` etc.) do not depend on any file here.

## Main programs (kept in the project root)

- `main.py`: main flow (market-wide limit-up short, TX region backtest)
- `index_region_backtest.py`: index region → next-day short of strong stocks (multi-threshold scan; the main research engine)
- `portfolio_backtest.py`: `PortfolioBacktester` (portfolio backtest engine)
- `data_loader.py`: data loading (FinMind + local CSV cache)
- `market_scanner.py`: limit-up / strong-stock event detection and day-trade short eligibility filter
- `strategy.py`: region classification and signal construction

## Archived files and why they were dropped

| File | What it is | Why it was dropped |
|------|------------|--------------------|
| `test_pipeline.py` | Pipeline validation on a 150-stock sample | Replaced by the market-wide version (`main.py`) |
| `test_intraday.py` | Feasibility test of minute bars (TaiwanStockKBar) | The API returns one stock for one day per call, too many calls; replaced by daily `high` |
| `test_minute.py` | Minute-bar data volume / limit-up touch test | Same as above: minute-level data for the whole market is not feasible; replaced by daily `high` |
| `test_event_minute.py` | Minute-bar test on event days | Same as above: minute-level route dropped |
| `diagnose_region.py` | TX region debugging script | Used to confirm that "open higher, close lower = 0" was a market-structure effect, not a bug; task done |
| `insample_outsample.py` | IS/OOS split of "open lower, close lower" | Samples came from only 4–5 days; not statistically meaningful |
| `cross_signal.py` | TX region × S&P 500 regime cross | Events too fragmented; Sharpe values were artifacts of single-day clustering |
| `sp500_signal.py` | S&P 500 same-direction / contrarian filter | Later merged into `market_scanner.py` (this standalone version archived) |
| `yearly_split_kgzd.py` | Yearly breakdown of three definitions of "open higher, close lower" events | One-off analysis script depending on `diagnose_region.py`; archived after the task was done |
| `backtest.py` | `DayTradingBacktester` (single-stock day-trading backtest engine) | Replaced by `portfolio_backtest.py` (portfolio version) |
| `signals.py` | Early single-stock signal template (generate_signals_matrix) | Replaced by the region signals in `strategy.py` / `index_region_backtest.py` |
| `test_index_data.py` | Availability and gap statistics probe for index data (TAIEX/TPEx) | One-off probe; conclusions merged into `index_region_backtest.py` |
| `test_broker.py` | Availability and field probe for broker-branch data (TradingDailyReport) | One-off data feasibility test; conclusions merged into `broker_analysis.py` |
| `test_size_turnover.py` | Availability and calculation check for market cap / turnover data (MarketValue, volume) | One-off data feasibility test; conclusions merged into the filters in `index_region_backtest.py` |
| `test_tpex_intraday.py` | Probe of existence, fields and history of the TPEx 5-second intraday index (`TaiwanStockEvery5SecondsIndex` / `TPExIndex`) | One-off data feasibility test; conclusions merged into `tpex_timing_analysis.py` |
| `atr_position_sizing.py` / `atr_reverse_position_sizing.py` | ATR volatility sizing (normal / reverse): both directions tested worse than the v6 equal-weight scheme; dropped | Volatility is not a useful sizing signal; v6 fixed amount + liquidity cap is best, so not adopted |
| `marketcap_position_sizing.py` | Three-tier market-cap sizing (different coefficients for large/mid/small caps, grid search) | Starting point of the market-cap sizing route; its backtest Calmar beat equal weight, but the whole route was not adopted after review (see below) |
| `marketcap_neutral_sizing.py` | Return-neutral market-cap tiers (average order size calibrated to v6 before comparing) | Same as above; intermediate version of the market-cap route |
| `marketcap_coef_grid.py` | Grid search of three-tier market-cap coefficients (versions B/C/D/E/F) | Same as above; used to search the best three-tier coefficients (version C Calmar 7.86) |
| `marketcap_continuous_sizing.py` | Continuous market-cap sizing (order size ∝ market cap, cap 2 / floor 0.3, calibrated k=1.536) | Final form of the market-cap route (Calmar 8.91); **the calibration constant was back-solved from history rather than derived from a market mechanism**, so it was not adopted after review |
| `marketcap_clip_sensitivity.py` | Robustness scan of 20 cap/floor clip settings for the continuous function | Supports that the version above is not overfit to the clip; archived with the market-cap route |

> **Why the market-cap sizing route (the 5 scripts above) was dropped:** the continuous version had the highest backtest Calmar (8.91 vs 6.93 for v6 equal weight), but its return-neutral calibration constant (k=1.536) was back-solved from "the historical average v6 order size". That is a fit to historical data, not a result derived from a market mechanism, and **after review by my senior the formula was judged to lack a sound rationale**. The whole market-cap sizing route was dropped and sizing went back to v6 equal weight (fixed amount + liquidity cap). The exploration is still recorded in `CHANGELOG.md` (v6→v7) and RESEARCH_LOG §3.18 for reference.
> Note: these 5 scripts originally depended on root-level modules such as `main_final.py` / `full_grid_search.py`; to re-run them after archiving, move them back to the root or adjust the import paths.

> The `test_*.py` files above are all **data feasibility tests**: once they confirmed that a FinMind dataset exists and checked its fields and coverage, their job was done and they no longer need to be re-run, so they are archived here.
>
> Note: `test_pipeline.py` and `test_event_minute.py` no longer existed in the project when it was archived; they are described here only for the record.
