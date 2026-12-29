# Next-day short of strong Taiwan stocks — version history

## Version comparison

| Version | Stop-loss basis | Sizing | Gap filter | Total P&L | Adjusted Sharpe | Max drawdown | Positive years |
|---|---|---|---|---|---|---|---|
| v1 original | entry price ×1.09 | fixed 1 lot (1,000 shares) | 0%–4% | +127,084 | 1.04 | -10,605 | 11/12 |
| v2 fixed amount | previous close ×1.09 | fixed NT$100k | 0%–4% | +140,303 | 0.70 | -27,631 | 9/12 |
| v3 wider gap | previous close ×1.09 | fixed NT$100k | -3%–4% | +208,128 | 0.78 | -38,164 | 8/12 |
| v4 opening-volume sizing | previous close ×1.09 | opening-volume adjusted (NT$100k / 20 days / 0.5%) | -3%–4% | +192,442 | 0.76 | -36,530 | 8/12 |
| v5 liquidity cap | previous close ×1.09 | liquidity cap (NT$1M / 10% of opening turnover) | -3%–4% | +2,081,974 | 0.78 | -363,581 | 8/12 |
| v6 liquidity cap | previous close ×1.09 | liquidity cap (NT$1M / 10% of opening turnover) | -3%–no limit | +12,011,857 | 0.72 | -1,733,339 | 11/12 |
| v7 final | previous close ×1.09 | liquidity cap (NT$1M / 10% of opening turnover; back to v6 equal weight) | -3%–no limit | +11,618,236 | 0.70 | -1,733,339 | 10/12 |

<sub>v5→v6 also changed the filters (gain threshold 8%→5%, market-cap cap NT$10B→NT$20B, turnover 0.5%→1%) and the index signal (three indices → TX AND TPEx). v6→v7 first switched to continuous market-cap sizing, but **after review that was removed and sizing went back to v6 equal weight** (see v6→v7 below). v7 also **formally adopts the TX near-month series with the real-time roll-spread correction** (see "Roll-spread correction" below); removing roll-gap misclassifications takes trades from 3,327 to 3,260 and Calmar from 6.93 to 6.70, and turns 2020 slightly negative (10 of 12 years positive). The table does not list filters, index set or the roll correction; see each version's notes.</sub>

## Reasons for each change

### v1 → v2: stop based on the previous close + fixed amount
**Changes:**
- Stop changed from "entry price ×1.09" to "previous close ×1.09"
- Sizing changed from "fixed 1 lot" to "fixed NT$100k"

**Reasons:**
- A fixed lot gives very different exposure for stocks at different prices (a NT$100 stock = NT$100k, a NT$20 stock = NT$20k, a 5× difference)
- A fixed amount keeps exposure per trade consistent, which is standard practice
- The stop basis moved to the previous close because "entry price ×1.09" depends on the opening gap; previous close ×1.09 is a more consistent and meaningful risk reference

**Cost:** Sharpe fell from 1.04 to 0.70 and drawdown widened from -10,605 to -27,631

### v2 → v3: gap filter widened to -3%–4%
**Change:**
- Gap floor lowered from 0% to -3% (gap-down events included)

**Reasons:**
- With the previous-close stop, gap-down trades are no longer shaken out by a stop that is too tight
- The gap range grid shows -3%–4% has the highest Sharpe (0.78) under the new stop basis
- Under the previous-close stop, a gap down (continued weakness the next day) is actually a good short signal

**Note:** this conclusion is the opposite of v1's "0%–4% is best"; the reversal comes from the different stop basis, not a contradiction.

### v3 → v4: opening-volume adjusted sizing
**Changes:**
- Sizing changed from "fixed NT$100k" to "opening-volume adjusted"
- Formula: order amount = NT$100k × min(1, today's opening volume / 20-day average volume)
- Plus a liquidity cap: no more than 0.5% of opening turnover

**Reasons:**
- A fixed amount ignores liquidity; for small caps the order can exceed what the market can absorb
- Opening-volume adjustment can:
  a. trade full size on liquid days
  b. shrink the position automatically on illiquid days, reducing impact cost
- The grid search shows N = 20 days is the most stable (Sharpe does not depend on the base amount)

**Total P&L dipped slightly from +208k to +192k, but sizing is more sensible**

### v4 → v5: base amount NT$1M + liquidity cap at 10% of opening turnover
**Changes:**
- Base amount raised from NT$100k to NT$1M
- Volume adjustment (N-day average volume) removed; replaced by a liquidity cap of "opening turnover × 10%"
- Formula: order amount = min(NT$1M, today's opening volume × open price × 10%)

**Reasons:**
- NT$1M is a realistic tradable size (NT$100k is too small for an institution or a serious trader)
- 10% of opening volume is a common estimate of how much can be absorbed; capping directly by today's turnover is more intuitive than an "N-day average volume ratio" and needs no look-back
- The volume adjustment was essentially just scaling (in the v4 grid, Sharpe depends almost only on N); a plain liquidity cap is simpler and keeps exposure consistent

**Total P&L grew about 10× (base amount ×10) and adjusted Sharpe rose slightly (0.76→0.78)**

### v5 → v6: TAIEX removed; index signal becomes TX AND TPEx
**Main change:**
- SIGNAL_COMBO changed from three indices (TX + TAIEX + TPEx) to two (**TX + TPEx**)

**Filters adjusted at the same time (settled after the filter_grid exploration):**
- Gain threshold 8% → 5%, market-cap cap NT$10B → NT$20B, turnover 0.5% → 1%
- Gap filter -3%–4% → **-3%–no limit** (no cap; widened after re-testing with gap_analysis)

**Reasons:**
- `index_ablation.py` tested 8 index combinations (other filters fixed): TAIEX is highly correlated with TX (both are the broad market), and **adding TAIEX dilutes the sample and lowers Calmar** — TX AND TPEx has Calmar 6.93 vs 6.44 for three indices, about 47% more trades (3,327 vs 2,267) and higher total P&L (+NT$12.01M vs +NT$9.55M).
- "No index filter" loses heavily (-NT$26.58M, Calmar -0.58), showing that the index "open lower, close higher" signal is the core edge.

**8 index combinations (fixed: gain 5–9.5% × market cap ≤ NT$20B × turnover ≥ 1% × gap -3%–no limit; sizing / stop / costs as v6; see output/index_ablation.png):**

| Combination | Trades | Trigger days | Total P&L | Max drawdown | Calmar | Win rate | Adjusted Sharpe | P&L per trade |
|---|---|---|---|---|---|---|---|---|
| No index filter | 46,518 | 2,758 | -26,576,008 | -45,443,035 | -0.58 | 55.06% | -0.49 | -571 |
| Only TX | 10,248 | 608 | +23,852,753 | -4,896,689 | 4.87 | 59.04% | 0.98 | 2,328 |
| Only TAIEX | 8,366 | 465 | +16,693,031 | -5,069,717 | 3.29 | 58.55% | 0.72 | 1,995 |
| Only TPEx | 4,835 | 311 | +11,565,742 | -2,980,413 | 3.88 | 58.10% | 0.60 | 2,392 |
| TX AND TAIEX | 5,686 | 312 | +16,174,953 | -3,792,264 | 4.27 | 59.41% | 0.81 | 2,845 |
| **TX AND TPEx (adopted in v6)** | 3,327 | 208 | +12,011,857 | -1,733,339 | **6.93** | 59.84% | 0.72 | 3,610 |
| TAIEX AND TPEx | 2,649 | 153 | +8,538,295 | -2,345,817 | 3.64 | 59.15% | 0.52 | 3,223 |
| TX AND TAIEX AND TPEx (original three indices) | 2,267 | 130 | +9,554,408 | -1,483,763 | 6.44 | 60.26% | 0.62 | 4,215 |

**v6 final results: 3,327 trades, 208 trigger days, total P&L +12,011,857, win rate 59.84%, Calmar 6.93, adjusted Sharpe 0.72, max drawdown -1,733,339, positive in 11 of 12 years.**

### v6 → v7: sizing changed to continuous market-cap tiers (full sizing exploration)

> **⚠ Removed (not adopted):** after review by my senior, the market-cap continuous sizing formula was judged to lack a sound rationale (its calibration constant was back-solved from historical data rather than derived from a market mechanism), so it was removed and sizing went back to v6 equal weight. The exploration (ATR tests, market-cap grid searches) is still recorded below and in RESEARCH_LOG §3.18 for reference, but it is not the adopted scheme. Current v7 sizing = v6 equal weight (fixed NT$1M + liquidity cap of 10% of opening turnover); before the roll correction, results are the same as v6 (Calmar 6.93, total P&L +12,011,857, Sharpe 0.72, drawdown -1,733,339).

**(Original exploration record below, kept for reference)**

**Change:** sizing from "fixed-amount equal weight" to "continuous market-cap tiers". Order size is proportional to market cap, capped at 2× and floored at 0.3×:

```
multiple = min(2.0, max(0.3, market_cap(NT$100M) / 100))
order amount = min(NT$1M × 1.536 × multiple, today's opening turnover × 10%)
```

**Full sizing exploration (all compared on the same set of trades, return-neutral, to separate "smart allocation" from "lower leverage"):**

| Sizing method | Calmar | Verdict |
|---|---|---|
| ATR volatility, reverse (bigger size for high volatility) | 2.55 | ❌ worst |
| ATR volatility, normal (bigger size for low volatility) | 4.87 | ❌ |
| v6 equal weight (fixed amount) | 6.93 | baseline |
| Three-tier market-cap grid (C: 0.6/1.1/1.7) | 7.86 | ✅ works but many parameters |
| **Continuous market-cap function (∝ market cap, cap 2 / floor 0.3)** | **8.91** | ✅ **best and simplest** |

- **ATR volatility failed:** normal Calmar 4.87, reverse 2.55; both directions are worse than equal weight — stock volatility is not a useful sizing signal (diagnosis: the reverse version had slightly higher total P&L, but single extreme high-volatility stocks blew up the drawdown). Dropped; code moved to `archive/`.
- **Market-cap tiers worked:** a per-market-cap-group analysis (under equal weight) shows systematically better quality for large caps (Calmar large 5.99 > mid 5.37 > small 3.95); the three-tier grid found version C with Calmar 7.86.
- **The continuous function was best:** `order amount ∝ market cap` is finer than three tiers (stocks within a tier are not treated as identical), has fewer parameters and is easier to explain; Calmar reached **8.91** (+29% vs v6), with better total P&L, drawdown and Sharpe.
- **Robustness check:** a scan of 20 clip settings, cap {1.5–2.5} × floor {0.2–0.5} (each recalibrated to be return-neutral), keeps Calmar on a **flat 8.7–8.9 plateau with no sharp jumps** in the reasonable range (cap 1.75–2.25, floor 0.2–0.4), showing it is not overfit.
- **Cap 2.0 is a natural boundary:** with the NT$20B market-cap cap, market cap / NT$10B is at most 2.0, so any cap ≥ 2.0 never binds; it is not a free parameter.

(Results of the original continuous-function exploration: 3,327 trades, total P&L +14,091,138, Calmar 8.91, Sharpe 0.79, drawdown -1,580,984 — **this is an unadopted exploration result, not current v7 performance**.)

**Current v7 final results (sizing = v6 equal weight + real-time roll-spread correction): 3,260 trades, 203 trigger days, total P&L +11,618,236, win rate 59.85%, Calmar 6.70, adjusted Sharpe 0.70, max drawdown -1,733,339, positive in 10 of 12 years.**
(Without the roll correction: 3,327 trades / +12,011,857 / Calmar 6.93 / 11 of 12 years positive; the difference comes from removing roll-gap misclassified signals, see "Roll-spread correction" below.)

---

## Optional enhancement: lock in profit at limit-down (not in the main strategy)

**Finding:** when a short position hits limit-down, covering early at the limit-down price earns on average NT$8,235 more per trade than holding to the close (64 cases, +NT$527k in total).

**Reason:** after a stock touches limit-down, the intraday/closing price usually rebounds from the low; covering while it is locked at limit-down is buying at the day's low.

**Effect if adopted:** Calmar 8.91 → 9.40 (+5.5%), Sharpe 0.79 → 0.81.

**Why it is not in the main strategy:** the mechanism assumes the buyer can fill at the limit-down price while it is locked, but in practice that depends on the bid queue and volume, and a full fill is not guaranteed. It triggers on only 1.9% of trades (64/3,327) and is a marginal optimization rather than a core edge.

It may be used at discretion in live trading, but it is not included in the main backtest results. (Validation script: `stop_at_limitdown.py`)

---

## Roll-spread correction: real-time correction replaces Panama back-adjustment (adopted)

> **✅ Adopted:** `get_index_frames` in `main_final.py` now loads the TX near-month series with `get_tx_data_roll_adjusted` (with fallback); this is the current v7 setting.

On a roll day the TX near-month series jumps from the old contract to the new one, and the basis between them creates a price gap that contaminates the "today's open vs yesterday's close" open-higher / open-lower classification (affecting the TX "open lower, close higher" signal).

**Change:** the original fix was a **Panama back-adjustment** (adjusting after the fact), which needs the full history and shifts every segment after each roll. It **cannot be used directly in live trading** (live trading has no future data). It was replaced by a **real-time roll-spread correction** (`data_loader.get_tx_data_roll_adjusted`):

- Check each day whether the near-month contract_date differs from the previous day (= a roll day).
- On roll day t, take the closes of the old and new contracts on **the most recent overlap day where both have prices** (searching back from t, basis ≤ t): `spread = new contract close(basis) − old contract close(basis)` (**only data available up to that day, no future information**).
- `adjusted open(t) = raw open(t) − spread`; close is not adjusted.
- Only if no overlap day can be found at all (extreme case) is the raw open kept, with a warning printed.

**Why:** Panama back-adjustment needs the full history to adjust after the fact — feasible in a backtest but not live; the real-time correction uses only **information available that day**, so **backtest logic matches future live order logic exactly**.

**Fallback (higher coverage):** TX near-month volume often rolls only on the day *after* settlement, when the old contract has already expired and there is no overlap on day t. The first version used only "overlap on day t", so only **48 of 137** roll days were corrected and the other 89 kept the raw open. The improved fallback uses the spread from **the most recent available overlap day** (usually settlement day t-1): the basis is still ≤ t, only already-existing data is used and nothing depends on the future. Coverage rises to **137/137** (48 same-day overlap + 89 most-recent-overlap fallback + 0 not found).

**Effect on the strategy (v6 equal weight, 2015–2026):**

| Version | Trades | Total P&L | Calmar |
|---|---|---|---|
| Current (uncorrected) | 3,327 | +12,011,857 | 6.93 |
| Real-time correction (same-day overlap only, 48/137) | 3,327 | +12,011,857 | 6.93 |
| **Real-time correction (with most-recent-overlap fallback, 137/137)** | 3,260 | +11,618,236 | 6.70 |

The roll days flipped by the same-day-overlap version do not coincide with TPEx signal days, so results are unchanged; with the fallback correcting all 137 roll days, TX "open lower, close higher" days go from 610 to 587, some of the flipped days fall on TPEx signal days, and trades drop by 67, total P&L by NT$394k, and Calmar from 6.93 to 6.70. This is **a result closer to live trading and logically correct** (misclassified signals from roll gaps are removed), not a parameter change that worsened performance, and **it is part of current v7**. (Validation script: `rollover_realtime_check.py`; Panama exploration in `rollover_spread_check.py`)

---

## v5 era: two execution channels compared separately (historical; v6 went back to a single channel)

| Metric | Day-trade sell allowed (main) | Margin/short day trade (secondary) |
|---|---|---|
| Trades | 286 | 231 |
| Trigger days | 105 | 98 |
| Total P&L | +2,081,974 | +1,944,235 |
| Win rate | 61.54% | 61.90% |
| Per-trade annualized Sharpe | 2.95 | 3.52 |
| Adjusted Sharpe | 0.78 | 0.85 |
| Max drawdown | -363,581 | -274,239 |
| Positive years | 8/12 | 9/12 |

**Conclusion: the margin/short day-trade subset performs slightly better (Sharpe 0.85 vs 0.78, smaller drawdown), covers about 80% of all events, and is the preferred execution channel.**

---

## Known limitations and to-dos

1. Borrow costs are not included in the backtest (borrow fees may eat into some of the profit)
2. Main-broker concentration data exists only from 2022, so the sample is small
3. No rigorous in-sample / out-of-sample split
4. Sizing uses "today's opening volume", which in practice is only known after the open
