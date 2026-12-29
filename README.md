# Taiwan Strong-Stock Next-Day Short Strategy (Index Mean Reversion)

## Summary
This project studies whether the intraday pattern of TAIEX futures (TX), the TAIEX index and the TPEx (OTC) index predicts how Taiwan's strongest stocks trade the next day, and builds a next-day short strategy from it. After several changes of direction (including dropping a limit-up event definition), the final rule is: **on days when TX and TPEx both open lower and close higher, short small, high-turnover strong stocks the next day**. Over 2015–2026 the strategy is positive in 10 of 12 years, with total P&L 6.70× its maximum drawdown. The project started with three indices; ablation showed TAIEX diluted the signal, so the final rule uses two. The full research process (grid searches, ablations, failed paths and robustness checks) is in [RESEARCH_LOG.md](RESEARCH_LOG.md) (in Chinese).

## Final strategy

### Signal
TX **and** TPEx both "open lower, close higher" on day T. TPEx is read at 09:07:00; TX near-month data is corrected for roll gaps in real time.
**Logic:** when both indices turn from a weak open to a higher close, sentiment has flipped from weak to strong, and the chasing demand behind the day's strongest stocks is likely to fade the next day.
See RESEARCH_LOG.md §3.14 (index ablation; TAIEX shown to dilute the signal).

### Stock selection
- **Day-T gain 5%–9.5% (limit-ups excluded)**
  **Logic:** a limit-up is a forced price stop, not true supply and demand; excluding gains above 9.5% avoids locked stocks that cannot be traded.
  See RESEARCH_LOG.md §3.15 (filter ablation: this is the most important filter).

- **Market cap ≤ NT$20B**
  **Logic:** market cap proxies liquidity; very small stocks have extreme moves and impact costs. The cap also limits drawdown.
  See RESEARCH_LOG.md §3.16 (full market-cap × turnover grid).

- **Turnover ≥ 1%**
  **Logic:** high turnover means real changes of hands that day, so the next-day reversal comes from real flows; low-turnover stocks are the strategy's confirmed net losers.
  See RESEARCH_LOG.md §3.5 and §3.16.

- **Next-day opening gap ≥ −3%**
  **Logic:** skip stocks that already open down more than 3%, which have over-reacted; no upper bound, since the gap filter's marginal value proved small.
  See RESEARCH_LOG.md §3.12.

### Execution
- **Entry:** short at the T+1 open.
- **Exit:** cover at the T+1 close, or earlier at the stop.
- **Stop:** previous close × 1.09.
  **Logic:** anchoring to the previous close rather than the entry price keeps a tight stop from closing positions on intraday bounces that would have been profitable.
  See RESEARCH_LOG.md §3.10.
- **Size:** NT$1M per trade, capped at 10% of the stock's opening traded value.
  **Logic:** equal weight with no bet on volatility or size; ATR-based sizing did not help, and a continuous market-cap weighting was dropped because its calibration was not rigorous enough.
  See RESEARCH_LOG.md §3.18.
- **Shorting route:** day-trade sell-first in cash stocks (stocks with short-sale quota preferred). See RESEARCH_LOG.md §3.7.
- **Roll correction:** TX data is corrected for roll gaps in real time, so the signal can be traded live. See RESEARCH_LOG.md §3.19.
- **Costs:** one-way slippage 0.15%. Commission and day-trade tax total 0.231% round trip in the backtest, slightly above the actual 0.207% (commission 0.1425% at a 20% discount rate on both sides, plus the 0.15% day-trade securities transaction tax), so costs are slightly conservative.

## Results (2015–2026)
| Metric | Value |
|---|---|
| Trades | 3,260 |
| Signal days | 203 |
| Total P&L (NT$) | +11,618,236 |
| Win rate | 59.85% |
| Total P&L ÷ max drawdown | 6.70 |
| Sharpe (incl. days with no position) | 0.70 |
| Max drawdown (NT$) | −1,733,339 |
| Positive years | 10 / 12 |

![Final strategy equity curve](output/final_equity_curve.png)
![Final strategy yearly P&L](output/final_yearly.png)

The results above include the real-time roll correction (total ÷ drawdown 6.70). The ablations and grid searches in RESEARCH_LOG.md were run on the v6 baseline before the roll correction (6.93). They compare filters and index sets against each other, so their conclusions do not depend on the correction and were not re-run.

## Known limitations
1. **Borrow costs are not modeled.** The strategy favors small, high-turnover stocks, so actual borrow fees and availability need checking.
2. **Broker-branch data is only available from 2022.** The branch-concentration findings need longer data (see RESEARCH_LOG.md §3.8).
3. **No formal in-sample / out-of-sample split.** Parameters were chosen on the full 2015–2026 sample; validation so far is year-by-year. A next step is 2015–2022 in-sample and 2023–2026 out-of-sample.
4. **Capacity is not modeled.** Every trade uses a fixed amount; live use needs a study of market depth.
5. **Day-trade tax before 2017-04-28 was 0.3%,** so costs for 2015 to early 2017 are understated.

## Repository layout
```
.
├── README.md                  # this file: final rule and results
├── RESEARCH_LOG.md            # full research process (grid searches, ablations, failures)
├── CHANGELOG.md               # version history
├── main_final.py              # entry point for the final strategy
├── index_region_backtest.py   # main backtest engine and early grid search
├── data_loader.py             # FinMind data download and cache (with roll correction)
├── market_scanner.py          # limit-up / strong-stock event detection
├── index_ablation.py          # index-signal ablation (§3.14)
├── filter_ablation.py         # filter ablation (§3.15)
├── filter_grid.py             # market-cap × turnover grid (§3.16)
├── full_grid_search.py        # full four-dimensional grid (§3.17)
├── rollover_realtime_check.py # roll-correction check (§3.19)
├── data/                      # market OHLCV cache (CSV)
│   ├── mv/                    # market-cap cache
│   └── broker/                # broker-branch cache
├── output/                    # research charts
└── archive/                   # abandoned paths and scripts
```

## How to run
```bash
python main_final.py
```

## Further reading
The full research process, every grid search, failed paths and robustness checks are in [RESEARCH_LOG.md](RESEARCH_LOG.md).
