# Next-day short of strong Taiwan stocks — full research process (RESEARCH LOG)

This document records the full research process, including every grid search, ablation, abandoned direction and failed case. For the final strategy logic only, see [README.md](README.md).

The research in §3.1–§3.17 was done on the **v6 baseline before the roll correction (Calmar 6.93)**; §3.19 records how the roll-spread correction was validated, and that correction is used in the final `main_final.py` (**final Calmar 6.70**), see [README.md](README.md).

> Section numbers follow the original README research flow and were not changed. These ablations and grid searches compare *relative* merit (which filter is better, which index combination is better), so their conclusions do not depend on the roll correction and they were not re-run on the v6 baseline; the roll correction only affects final absolute performance (see §3.19 and the README results table).

---

## Research flow

### Part 1: behavior of the market indices

#### 1.1 Gap characteristics of the three indices
Compared the distribution of intraday gaps for TX futures, the TAIEX index and the TPEx index. TX futures gap the most (std 0.61%), TAIEX is in between (std 0.33%), and TPEx barely gaps (std 0.11%) — this shaped the choice of region thresholds later on.

#### 1.2 Region definition
A four-quadrant "open higher / open lower × close higher / close lower" classification:
- Open higher, close higher; open higher, close lower; open lower, close higher; open lower, close lower

Each of the three indices is classified independently.

#### 1.3 First region backtest of the three indices (shorting one TX futures contract)
For each of the three indices (TX, TAIEX, TPEx) and each of its four regions, tested the performance of shorting one TX futures contract the next day.

### Backtest specification
| Item | Setting |
|---|---|
| Signal source | Regions of the TX, TAIEX and TPEx indices |
| Instrument | TX near-month futures |
| Contract | Mini-TAIEX (MTX), NT$50 per point |
| Contracts | 1 |
| Commission | NT$100 per contract (NT$200 round trip) |
| Futures transaction tax | NT$50 per contract |
| Slippage | 1 point (= NT$50 per contract) |
| Margin | about NT$20,750 per contract (varies) |

### TX vs MTX conversion
| Item | TX (big) | MTX (mini) |
|---|---|---|
| Value per point | NT$200 | NT$50 |
| Futures transaction tax | NT$200 per contract | NT$50 per contract |
| Margin | about NT$83,000 | about NT$20,750 |
| P&L multiple | 4× the mini | baseline |

This study uses the mini contract as the unit; to convert to the big contract, multiply all P&L by 4.

**Conclusion: "open lower, close lower" initially looked best for all three indices, but this only shorts TX futures themselves and does not involve individual stocks yet.**

(The cumulative P&L charts for this early exploration were drawn by a script that was never committed to the repository, so they have been removed; the conclusion above is kept.)

---

### Part 2: early exploration (limit-up stocks; abandoned)

#### 2.1 Close-locked limit-up events × TX four quadrants
Events defined as "close = limit-up price" (626 events, 2015–2026).
**Conclusion: events are heavily concentrated on about 15–20 market surge days; the sample is fragmented and not statistically meaningful.**

#### 2.2 Intraday limit-up touch (high version)
Definition widened to "the day's high touches the limit-up price" (1,061 events).
**Conclusion: events are still concentrated on nearby trading days; the problem is not solved.**

#### 2.3 TX × S&P 500 cross-check
Tested a "TX region × global same-direction / contrarian" cross signal.
**Conclusion: crossing fragments the sample further (some combinations have only 4–11 trading days); the high Sharpe values are artifacts of single-day clustering, not a real edge.**

> This exploration led to the key pivot: drop "limit-up" as the event definition and use a "gain threshold" instead, which greatly enlarges the sample.

---

### Part 3: shorting strong stocks (the direction finally adopted)

#### 3.1 First test of the strong-stock threshold
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

Taking the TPEx "open lower, close higher" region as an example, tested strong-stock gain thresholds of 5%–9% and found a clear Sharpe peak at 7–8% (the other three regions show no such structure; most are negative or fluctuate without a pattern). This supported locking in "open lower, close higher" as the main signal direction.

![Strong-stock threshold × region Sharpe scan (TPEx)](output/tpex_strong_sharpe.png)

#### 3.2 Three-index signal combinations (AND/OR)
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

Compared single indices with stacked indices (AND).

![Performance of three-index signal combinations](output/signal_combo.png)

**Conclusion: all three indices opening lower and closing higher together (AND) is clearly better than any single index; Sharpe rises from 0.67 for the best single index to 0.91 (before trading costs). TAIEX alone is weak (Sharpe 0.09) but still contributes as one of the AND conditions — its role is "confirmation" rather than an "independent signal".**

#### 3.3 Adding real trading costs
Re-examined with an 8% stop and 0.15% slippage.
**Conclusion: Sharpe falls from 0.91 to 0.47; trading frictions eat about half of the performance, so much of the earlier frictionless Sharpe was theoretical.**

#### 3.4 Market-cap filter (grid search)
Tested market-cap caps of NT$0.5B / 1B / 2B / 3B / 5B / 10B / 20B / no limit.

![Market-cap grid search](output/size_grid.png)

**Conclusion: with market cap ≤ NT$10B, Sharpe jumps from 0.47 to 2.82 and maximum drawdown shrinks by an order of magnitude. An 8% gain in a large cap is mostly real momentum that continues (shorts get squeezed), while an 8% gain in a small cap is more often emotional chasing (it tends to fall back the next day).**

※ This is exploration from the early (8% gain) version; the full v6 market-cap × turnover cross analysis is in §3.16.

#### 3.5 Turnover filter (grid search)
Tested turnover floors of 0.5% / 1% / 1.5% / 2% / 3% / 5% / no limit.

![Turnover grid search](output/turnover_grid.png)

**Conclusion: the higher the turnover, the better the short performance; low-turnover strong stocks are where the strategy's net losers come from.**

※ This is exploration from the early (8% gain) version; the full v6 market-cap × turnover cross analysis is in §3.16.

#### 3.6 Market cap + turnover combined
Stacked the two filters (market cap ≤ NT$10B and turnover ≥ 0.5%).
**Conclusion: Sharpe reaches 3.16 and maximum drawdown shrinks to -26,140; the yearly breakdown is positive in 10 of 12 years and does not rely on a single year (2021, 2023, 2024 and 2025 all contribute meaningfully).**

#### 3.7 Day-trading restriction classes
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

Following Taiwan's cash day-trading rules, events were split into three classes: day-trade sell allowed / sell-first suspended / margin/short day trade.

![Performance by day-trading restriction class](output/daytrade_class.png)

**Conclusion: about 80% of events also have short-sale quota (class 3), and that subset performs slightly better than the whole (Sharpe 3.31 vs 3.16), which partly eases the concern about borrow availability, though actual borrow supply still needs checking.**

> **Addendum (final strategy):** the final strategy backtests the two classes separately: day-trade sell allowed is the main execution channel, and margin/short day trade is the secondary channel (borrow supply and fees need extra confirmation). Results for both are in the "final strategy and performance" section.

#### 3.8 Broker-branch data
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

Tested two broker-branch features (data covers only 2022 onward):

**1. Number of brokers chasing the high** (number of branches that bought at the day's highest price)

| Group | Events | Average P&L per trade | Sharpe | Win rate |
|---|---|---|---|---|
| 1–2 | 26 | NT$708 | 5.78 | 61.5% |
| 3–5 | 27 | NT$592 | 3.98 | 63.0% |
| 6 or more | 110 | NT$792 | 4.19 | 60.0% |

A cumulative P&L curve is easily misleading because of the different sample sizes — the "6 or more" group has 4 times as many events as the others, so its total P&L is naturally higher. Comparing "average P&L per trade" and "Sharpe" instead shows the three groups are of similar quality (about NT$600–800 per trade, Sharpe bouncing between 4 and 6 with no monotonic relationship), so the number of brokers chasing the high has no stable power to separate next-day short performance; the original hypothesis does not hold.

**2. Main-broker concentration** (share of volume bought by the top three net-buying branches)

![Performance by main-broker concentration group](output/broker_concentration.png)

**Conclusion: against intuition, the low-concentration group (<10%, scattered retail chasing) has the highest win rate (71.7%), better than the high-concentration group (~55%). A likely explanation is that stocks controlled by a main player still have support the next day, while stocks pushed up by retail have no follow-through buyers and fall back naturally. But because broker data exists only from 2022, the sample (53 trades) is small, so this is listed as a "potential filter" rather than formally adopted.**

#### 3.9 Robustness re-test of the strong-stock threshold (with the full filters)
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

With the market-cap + turnover filters applied, re-tested thresholds of 5%–9%.

![Threshold grid search (with filters)](output/threshold_grid_with_filters.png)

| Threshold | Trades | Total P&L | Win rate | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| 5% | 2669 | +661,215 | 59.8% | 1.69 | -112,199 |
| 6% | 1605 | +509,640 | 60.7% | 2.22 | -58,517 |
| 7% | 845 | +279,342 | 59.1% | 2.27 | -45,855 |
| 8% | 389 | +188,775 | 58.6% | 3.16 | -26,140 |
| 9% | 115 | +45,612 | 53.0% | 3.27 | -10,821 |

**Conclusion: with the filters added, win rates for thresholds of 5%–8% are stable at 58–61% and all returns are positive, so the strategy's edge is not sensitive to the threshold (not overfit to a single parameter). The threshold becomes a trade-off between "total return size" and "risk-adjusted return": a lower threshold gives more total P&L and capacity but a lower Sharpe; a higher threshold gives better Sharpe and drawdown control but smaller absolute amounts. The 8% finally used is a compromise leaning toward Sharpe; if capacity and total return come first, 6%–7% is more attractive.**

#### 3.10 Stop-loss optimization (grid search)
Tested stops of 1%–10% and no stop. The chart below is the grid under the **"previous-close stop basis"** used from v2 onward (stop price = previous close × (1 + stop %)), run with the three-index signal (TX AND TAIEX AND TPEx) used at the time. (The original 8% version used an "entry-price stop", whose conclusions no longer apply to v6; this chart is the previous-close version.)

![Stop-loss grid search (previous-close stop basis)](output/stoploss_grid_v2.png)

**Conclusion (previous-close stop basis):** under this basis tight stops (1–3%) perform badly — when a stock opens 0–4% higher, `previous close × (1 + tight stop %)` is often near or even below the entry price, so the stop "triggers at the open" and washes out the signal. Sharpe rises monotonically as the stop widens and flattens out at **9% → 10% → no stop**. The strategy is essentially an intraday mean-reversion trade ("short at the open, cover at the close") and should not use a tight stop; the final choice is 9% (previous-close basis), which almost never triggers and only provides disaster protection.

#### 3.11 Optimizing the TPEx opening observation time
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

Tested how using different points in time between 09:00:00 and 09:10:00 after the TPEx open to classify the region affects strategy performance. Using 5-second intraday data (TaiwanStockEvery5SecondsIndex, data_id='TPExIndex'), first scanned 121 slices at 5-second granularity to see the overall trend, then re-tested at 1-minute granularity to confirm stability and avoid overfitting a single point.

![Opening-time optimization (1-minute granularity)](output/tpex_timing_heatmap_1min.png)

**Conclusion:**
- At 09:00:00 the opening auction has not settled; Sharpe is near 0 and unusable
- From 09:01:00 to 09:06:00 Sharpe climbs gradually to near the daily-open baseline (Sharpe 3.16)
- 09:07:00–09:10:00 forms a stable plateau (mean Sharpe 3.63, lasting 3 minutes), not a noisy single-point spike
- The peak is at 09:07:00 (Sharpe 3.85), and neighboring times stay high too, so the window has a stable signal and is not overfit

**Final choice: use 09:07:00 as the TPEx opening observation time** (compared with the daily open, which is only available after the close, this lets the signal be confirmed within 7 minutes of the open, which is practical for live trading)

#### 3.12 Opening-gap range analysis
Tested short performance for different ranges of strong stocks' next-day opening gap (relative to the previous close). The chart below is the single-bucket and continuous-range analysis under **the three-index signal (TX AND TAIEX AND TPEx)** with the v6 engine (gain 5–9.5%, previous-close stop, liquidity-capped sizing).

Gap definition: (open on T+1 − close on T) / close on T

![Opening-gap range analysis](output/gap_range_v2.png)

**The gap filter was finally changed from 0%–4% to -3%–no limit.** The early version (8% gain, fixed lots, entry-price stop) concluded that "a small gap up of 0%–4% is best"; re-testing with the v6 engine (fixed amount / previous-close stop) overturned that — **including gap-downs to -3% gives better Calmar and total P&L**: the best single bucket is D (2%–4%, Calmar 6.44), while **the best continuous range is "-3%–no limit"** (highest total P&L with the smallest drawdown). Overall, **the gap filter contributes little at the margin** under v6 (see the §3.15 filter ablation: dropping the gap floor only lowers Calmar from 6.93 to 5.89), so the final gap filter is **-3%–no limit** (only large gap-downs are excluded).

#### 3.13 Position-sizing grid search
*(Note: this section uses early parameters with an 8% gain threshold and is kept as a record of the research process)*

Tested the best parameters for "opening-volume adjusted sizing".

Sizing formula:
order amount = base amount × min(1, today's opening volume / N-day average volume), and no more than today's opening volume × open price × cap coefficient

Grid parameters:
- Base amount: 50,000 / 100,000 / 200,000
- Average-volume days N: 5 / 10 / 20
- Opening-volume cap coefficient: 0.5% / 1% / 2%

27 combinations in total

![Position-sizing grid search heatmap](output/position_sizing_grid.png)

**Conclusion:**
Sharpe is determined almost only by the "average-volume days N" and does not depend on the base amount or the cap coefficient. N = 20 days (Sharpe 0.76) > N = 10 days (0.75) > N = 5 days (0.68).

The base amount and cap coefficient only scale total P&L and drawdown proportionally (Sharpe unchanged), so the choice depends purely on capital size and drawdown tolerance:

| Version | Base amount | Avg-volume N | Cap coefficient | Total P&L | Sharpe | Max drawdown |
|---|---|---|---|---|---|---|
| Conservative | 50,000 | 20 days | 2.0% | +101,552 | 0.76 | -20,207 |
| Moderate (adopted) | 100,000 | 20 days | 0.5% | +192,442 | 0.76 | -37,436 |
| Aggressive | 200,000 | 20 days | 1.0% | +384,937 | 0.76 | -74,879 |

The moderate version (base NT$100k, N = 20 days, cap 0.5%) was adopted, balancing absolute return and drawdown control.

> **Later (v5):** because the "average-volume adjustment" is essentially just scaling (Sharpe depends almost only on N), it was later replaced by the simpler "base amount NT$1M + liquidity cap of 10% of opening turnover"; see v4→v5 in CHANGELOG.md. The grid above is the historical record of that exploration.

#### 3.14 Index-condition ablation (removing TAIEX)
With the other filters fixed (gain 5–9.5% × market cap ≤ NT$20B × turnover ≥ 1% × gap -3%–no limit; sizing / stop / costs as in the final version), tested how 8 index-signal combinations affect performance.

![Index-condition ablation](output/index_ablation.png)

**Conclusion:**
- **No index filter** (shorting every strong stock regardless) loses NT$26.58M with Calmar -0.58 — the index "open lower, close higher" signal is the strategy's core edge.
- Any single index turns the result positive; **TX alone is strongest** (Calmar 4.87), TPEx next (3.88), TAIEX weakest (3.29).
- **TX AND TPEx has the highest Calmar (6.93)**, better than the original three indices (6.44): about 47% more trades (3,327 vs 2,267) and higher total P&L (+NT$12.01M vs +NT$9.55M).
- **TAIEX is a diluting factor:** TAIEX and TX are both the broad market and highly correlated, so adding TAIEX brings little extra information but narrows the sample too much. **v6 therefore drops TAIEX and the signal becomes TX AND TPEx.**

| Index combination | Trades | Total P&L | Calmar | Win rate | Adjusted Sharpe |
|---|---|---|---|---|---|
| No index filter | 46,518 | -26,576,008 | -0.58 | 55.06% | -0.49 |
| Only TX | 10,248 | +23,852,753 | 4.87 | 59.04% | 0.98 |
| Only TAIEX | 8,366 | +16,693,031 | 3.29 | 58.55% | 0.72 |
| Only TPEx | 4,835 | +11,565,742 | 3.88 | 58.10% | 0.60 |
| TX AND TAIEX | 5,686 | +16,174,953 | 4.27 | 59.41% | 0.81 |
| **TX AND TPEx (adopted in v6)** | 3,327 | +12,011,857 | **6.93** | 59.84% | 0.72 |
| TAIEX AND TPEx | 2,649 | +8,538,295 | 3.64 | 59.15% | 0.52 |
| TX AND TAIEX AND TPEx | 2,267 | +9,554,408 | 6.44 | 60.26% | 0.62 |

#### 3.15 Filter ablation
Purpose: check whether each filter is needed rather than overfit — with the signal (TX AND TPEx), stop, sizing and costs fixed, remove one filter layer at a time and observe the effect on Calmar and other metrics.

![Filter ablation](output/filter_ablation.png)

| Combination | Trades | Trigger days | Total P&L | Max drawdown | Calmar | Win rate | Adjusted Sharpe | P&L per trade |
|---|---|---|---|---|---|---|---|---|
| **1. All filters (v6)** | 3,327 | 208 | +12,011,857 | -1,733,339 | **6.93** | 59.84% | 0.72 | 3,610 |
| 2. Drop gain cap | 6,067 | 208 | +218,371 | -6,283,502 | 0.03 | 55.13% | 0.01 | 36 |
| 3. Drop market cap | 4,191 | 208 | +12,513,841 | -2,007,323 | 6.23 | 58.94% | 0.61 | 2,986 |
| 4. Drop turnover | 5,440 | 208 | +8,715,305 | -4,032,009 | 2.16 | 57.15% | 0.41 | 1,602 |
| 5. Drop gap floor | 3,480 | 208 | +11,441,613 | -1,941,475 | 5.89 | 59.31% | 0.66 | 3,288 |
| 6. Gain filter only | 7,491 | 210 | -4,641,881 | -7,529,851 | -0.62 | 53.02% | -0.17 | -620 |
| 7. No filters | 401,660 | 210 | -547,911,993 | -573,849,336 | -0.95 | 36.88% | -0.99 | -1,364 |

**Conclusion:** the v6 filter set's Calmar (6.93) is the highest of all tested combinations, showing that each filter layer manages a specific risk and is not overfit:

- **The gain cap (9.5%) is the most important filter**; without it Calmar collapses to 0.03, because stocks locked at limit-up that are no longer excluded do not pull back the next day, and shorting them causes large losses
- **The turnover filter** comes next; without it Calmar drops to 2.16, reflecting the noise and impact cost of illiquid stocks
- **The gap floor** contributes moderately; without it Calmar drops to 5.89
- **The market-cap filter** contributes least (6.93→6.23); its main effect is lowering drawdown rather than raising returns

Extreme comparison: with no filters at all, the strategy loses NT$548M over 400,000 trades with a win rate of only 36.88%, showing that the filter set is a prerequisite for profitability rather than an overfit choice of best parameters after the fact.

#### 3.16 Full market-cap × turnover cross grid (v6)
On the v6 base (TX AND TPEx, gain 5%–9.5%, gap -3%–no limit), re-tested all 30 combinations of market-cap cap × turnover floor (6 market-cap levels × 5 turnover levels) to check whether the current parameters are optimal.

![v6 market-cap × turnover cross heatmap](output/filter_grid_v6_heatmap.png)

**Top 5 (by Calmar):**

| Rank | Market-cap cap | Turnover floor | Trades | Total P&L | Calmar | Adjusted Sharpe |
|---|---|---|---|---|---|---|
| **1** | **NT$20B** | **1%** | 3,327 | +12,011,857 | **6.93** | 0.72 |
| 2 | No limit | 1% | 4,191 | +12,513,841 | 6.23 | 0.61 |
| 3 | NT$20B | 2% | 2,384 | +8,954,613 | 6.04 | 0.71 |
| 4 | No limit | 2% | 2,997 | +9,389,825 | 5.40 | 0.61 |
| 5 | NT$10B | 2% | 1,877 | +6,796,938 | 5.23 | 0.69 |

**Conclusion:** the current v6 parameters (market cap ≤ NT$20B, turnover ≥ 1%) have the highest Calmar (6.93) of the 30 combinations, so they are not an arbitrary choice but the best result of a systematic search. Turnover ≥ 1% is the key sweet spot; going lower (≤ 0.5% or no limit) clearly lowers Calmar. The market-cap cap mainly controls drawdown rather than raising returns — to go for higher absolute returns while tolerating a slightly larger drawdown, "no market-cap limit × turnover 1%" is an option (total P&L +NT$12.5M, Calmar 6.23).

#### 3.17 Full four-dimensional grid and two strategy versions (robust v6 vs aggressive TX-only)
A full four-way cross of index combination × market cap × turnover × gap (3×4×3×4 = 144 combinations). **v6 (TX+TPEx / NT$20B / 1% / -3%–no limit) ranks 1st of 144 by Calmar (6.93)**, showing the current parameters are the global optimum of the full search (by the Calmar criterion).

But if the goal is absolute return / Sharpe / capacity, the 9th-ranked **"TX only" route** (market cap ≤ NT$10B, turnover ≥ 0.5%, gap ≥ 0%) stands apart:

##### The two strategy versions

| Metric | Robust v6 (TX+TPEx, Calmar first) | Aggressive TX-only (return first) |
|---|---|---|
| Trades | 3,327 | 7,006 |
| Trigger days | 208 | 601 |
| Total P&L | +12,011,857 | +18,990,695 |
| Win rate | 59.84% | 60.63% |
| Calmar | **6.93** | 5.70 |
| Adjusted Sharpe | 0.72 | **1.13** |
| Max drawdown | **-1,733,339** | -3,334,016 |
| Positive years | **11/12** | 10/12 |

The two differ in **risk preference**, not quality: TX-only has nearly 3 times as many trigger days and more spread-out trades, so its **daily Sharpe is higher (1.13)**, returns are 58% higher and capacity is much larger; but its **largest single drawdown is about twice as big**, so its Calmar is lower. v6 has the smallest drawdown and the steadiest years, and is the default version.

##### TX-only maximum drawdown in detail
![TX-only equity curve and maximum drawdown period](output/tx_only_drawdown.png)

TX-only's maximum drawdown runs from **2022-10-21 to 2023-09-14 (-NT$3.31M)**, spanning 63 trading days / 328 calendar days, and **recovered to the previous high on 2024-06-11**. The key point is that it is **a spread-out, long grind rather than a single event**:

- The period has 767 trades with the win rate down to 52.28% (60.6% for the full period) — a **market-wide weakening of the edge**
- The worst single trading day accounts for only 23.3% of the period's loss; the 5 worst stocks together account for 28.7%; 251 of 506 stocks in the period lost money — **no single day or single stock dominates**
- Compared with a "single blow-up", this kind of spread-out drawdown is easier to manage with diversification and position control, and it fully recovered afterwards

**Conclusion:** v6 is the default (robust, global Calmar optimum, smallest drawdown); TX-only is an optional aggressive version (higher return and Sharpe, larger capacity, but it has to endure a spread-out drawdown about twice as large and lasting nearly a year). Both versions hold up over the full 2015–2026 period.

#### 3.18 Position-sizing exploration (ATR failed / market-cap tiers)

> ※ The continuous market-cap sizing recorded in this section was **not adopted after review** (its calibration constant was back-solved from historical data rather than derived from a market mechanism); current sizing = v6 equal weight (fixed amount + liquidity cap). The material below is **kept as a record of the research process** to show the exploration results, not as a recommendation.

##### The continuous market-cap formula explored (not adopted)

```
market-cap multiple = min(2.0, max(0.3, market_cap(NT$100M) / 100))
order amount = min(NT$1.536M × market-cap multiple, opening turnover × 10%)
```

where NT$1.536M = NT$1M (base amount) × 1.536 (calibration constant), and the final number of shares = floor(order amount / entry price).

##### What the two bounds mean

- **Cap 2.0:** exactly the boundary set by the market-cap filter (NT$20B) (NT$20B ÷ NT$10B = 2.0), not an extra free parameter — larger market caps get larger positions, but since the stocks are all ≤ NT$20B, the multiple can never exceed 2.0.
- **Floor 0.3:** prevents very small caps from getting a position so small that it is meaningless.

##### Where the calibration constant k = 1.536 comes from

The raw (uncalibrated, k = 1) form of the continuous function is:

```
order amount = NT$1M × market-cap multiple × k
```

With k = 1, because the strategy's stocks (market cap ≤ NT$20B) are mostly between NT$5B and NT$15B, the multiple is generally below 1, so the average order amount over the 3,327 trades is only **NT$635,601**, below **NT$980,012** for the v6 equal-weight version.

Comparing the k = 1 version with v6 directly would mix two effects, "how capital is allocated" and "overall size", which is not a fair comparison. So k was calibrated as:

```
k = v6 average order amount / raw formula (k=1) average order amount
  = 980,012 / 635,601
  ≈ 1.536
```

After calibration the average order amount is **NT$975,000**, the same scale as v6, so the later Calmar comparison (8.91 vs 6.93) reflects only the merit of **the allocation logic**, not an artifact of scaling.

##### Sizing methods explored: ATR failed, market cap worked

With the signal / filters / stop fixed, sizing methods were explored systematically. All comparisons use **the same set of trades and are return-neutral** (average order amount calibrated to about NT$980k), separating "smart allocation" from "simply lower leverage".

| Sizing method | Calmar | Verdict |
|---|---|---|
| ATR volatility, reverse (bigger size for high volatility) | 2.55 | ❌ worst |
| ATR volatility, normal (bigger size for low volatility) | 4.87 | ❌ |
| Equal weight (fixed amount, v6) | 6.93 | baseline |
| Three-tier market-cap grid (0.6/1.1/1.7) | 7.86 | above equal weight but many parameters |
| Continuous market-cap function (the formula above, not adopted) | 8.91 | highest in the exploration, but relies on historical calibration |

- **ATR volatility failed:** normal (bigger size for low volatility) Calmar 4.87, reverse (bigger size for high volatility) 2.55; both directions are worse than equal weight — **stock volatility is not a useful sizing signal** (dropped; code moved to archive/).
- **Market-cap tiers show a signal:** a per-market-cap-group analysis (under equal weight) shows systematically better quality for large caps (Calmar large 5.99 > mid 5.37 > small 3.95); moving capital toward large caps helps in the backtest.
- **The continuous function scores highest in the backtest:** order amount ∝ market cap reaches Calmar 8.91 on this sample (+29% vs v6), but its return-neutral calibration constant (k = 1.536) was back-solved from the historical average order amount rather than derived from a market mechanism, **so after review it was judged to lack a sound rationale and was not adopted**.

##### Robustness check (20 cap × floor settings, each recalibrated to be return-neutral)

![Robustness of the clip parameters for continuous sizing](output/marketcap_clip_sensitivity.png)

In the reasonable range (cap 1.75–2.25, floor 0.2–0.4) Calmar stays on a **flat 8.7–8.9 plateau with no sharp jumps**, so it is not overfit with respect to the clip parameters; cap 2.0 is the natural boundary from the market-cap filter above and never binds.

> **Summary (neutral):** the continuous market-cap function scores highest in the backtest, but its return-neutral calibration constant was back-solved from history rather than derived from a market mechanism, so it was not adopted after review; current sizing stays at v6 equal weight (fixed amount + liquidity cap). This section keeps the exploration for future reference.

---

## This week's research (7/13 – 7/18)

#### 3.19 Roll-spread correction (real-time correction; adopted)

On a roll day the TX near-month series jumps from the old contract to the new one, and the basis between them (contango/backwardation) creates a price gap that contaminates the "today's open vs yesterday's close" open-higher / open-lower classification (affecting the TX "open lower, close higher" signal); the intraday close-vs-open comparison uses the same contract and is unaffected, so **only the region of roll days can be misclassified**.

##### Method: real-time correction replaces Panama back-adjustment
- **Panama back-adjustment (after the fact):** shifts every segment after each roll; it needs the full history and works in a backtest but **cannot be used in live trading** (live trading has no future data).
- **Real-time roll-spread correction** (`data_loader.get_tx_data_roll_adjusted`, **finally adopted**): check each day whether the near-month contract_date differs from the previous day (= a roll day); on roll day t, take the closes of the old and new contracts on **the most recent overlap day where both have prices** (searching back from t, basis ≤ t, usually settlement day t-1): `spread = new contract close(basis) − old contract close(basis)`; `adjusted open(t) = raw open(t) − spread`, close unchanged. Only data available up to that day is used, nothing depends on the future, and **backtest logic matches live order logic**.

##### Descriptive statistics of the roll spread (137 roll days)
Mean -33.6 points, mean absolute 61.9 points, range -516 to +258; 93 days with a negative spread (new < old) and 43 with a positive one — consistent with TX futures' usual backwardation (cash dividend yield above funding cost).

##### Fallback coverage
TX near-month volume often rolls only on the day *after* settlement, when the old contract has already expired and there is no overlap on day t. Using only "overlap on day t" corrects only **48 of 137** roll days; with the "most recent available overlap day" fallback, coverage rises to **137/137** (48 same-day overlap + 89 most-recent-overlap fallback + 0 not found).

##### Effect on the strategy (v6 equal weight, 2015–2026)
| Version | Trades | Total P&L | Calmar |
|---|---|---|---|
| Uncorrected | 3,327 | +12,011,857 | 6.93 |
| Real-time correction (same-day overlap only, 48/137) | 3,327 | +12,011,857 | 6.93 |
| **Real-time correction (with most-recent-overlap fallback, 137/137)** | 3,260 | +11,618,236 | 6.70 |

The roll days flipped by the same-day-overlap version do not coincide with TPEx signal days, so results are unchanged; with the fallback's full correction, TX "open lower, close higher" days go from 610 to 587, some flipped days fall on TPEx signal days, and trades drop by 67 and Calmar from 6.93 to 6.70. This result, after removing misclassified roll-gap signals, is **more logically correct and closer to live trading**, and **is used in the final `main_final.py`**.

(Validation script: `rollover_realtime_check.py`; Panama exploration in `rollover_spread_check.py`)

---

#### 3.20 Market cap × liquidity four-quadrant sizing test (not adopted)

**Purpose:** building on §3.18 (continuous market-cap function) and §3.16 (market-cap × turnover cross), test whether combining "market cap" and "liquidity (turnover)" into a two-dimensional quadrant and giving each quadrant a different position weight can beat v6 equal weight on a return-neutral basis. The quadrants are **split dynamically** — on each trigger day, the median market cap and median turnover of that day's qualifying strong stocks each make one cut, giving four quadrants.

**Four coefficient matrices** (HH = high cap, high liquidity; HL = high cap, low liquidity; LH = low cap, high liquidity; LL = low cap, low liquidity):

| Version | HH | HL | LH | LL | Tilt |
|---|---|---|---|---|---|
| A | 2.0 | 1.0 | 1.0 | 0.5 | More on high cap / high liquidity, less on small cap / low liquidity |
| B | 0.5 | 1.0 | 1.0 | 2.0 | Reverse: more on small cap / low liquidity |
| C | 2.0 | 0.5 | 1.0 | 1.0 | More on high cap / high liquidity, less on high cap / low liquidity |
| D | 1.0 | 2.0 | 0.5 | 1.0 | More on high cap / low liquidity, less on low cap / high liquidity |

Sizing: target order amount = base amount × quadrant coefficient; the base amount is calibrated by bisection so that each version's **average order amount matches v6 equal weight** (return-neutral, all ≈ 979,848); actual order amount = min(target, opening turnover × 10%). Other conditions are the same as the current strategy (including the roll-spread correction).

**Distribution of events across quadrants (3,260 trades):** HH 986 (30.2%), HL 698 (21.4%), LH 698 (21.4%), LL 878 (26.9%) — all four quadrants have enough samples (HL = LH is the natural symmetry of two independent median cuts on the same day).

**Comparison (return-neutral, average order amount all at 979,848; trade count and win rate are identical across versions because sizing only changes each trade's amount):**

| Version | Average order amount | Trades | Total P&L | Max drawdown | Calmar | Win rate | Adjusted Sharpe |
|---|---|---|---|---|---|---|---|
| Current v6 (equal weight) | 979,848 | 3,260 | +11,618,236 | -1,733,339 | 6.70 | 59.85% | 0.70 |
| **Version D** | 979,848 | 3,260 | +12,548,794 | **-1,572,936** | **7.98** | 59.85% | **0.76** |
| Version A | 979,848 | 3,260 | +12,031,716 | -1,735,124 | 6.93 | 59.85% | 0.71 |
| Version C | 979,848 | 3,260 | +10,695,302 | -1,778,197 | 6.01 | 59.85% | 0.64 |
| Version B | 979,848 | 3,260 | +9,720,199 | -1,915,049 | 5.08 | 59.85% | 0.57 |

**Conclusion:** version D (more on high cap / low liquidity, less on low cap / high liquidity) has the highest Calmar (7.98), but the same problem as §3.18 appears again — the coefficient matrices (four arrangements of 2.0/1.0/1.0/0.5) were **chosen by looking at historical results and picking the best arrangement**, not derived from market logic, which is **data mining rather than an explainable rule**. The direction of the market-cap dimension (high cap better than low cap) matches the earlier findings in §3.16 and §3.18, but **there is currently no consistent theory, independent of this backtest, for which way to tilt on liquidity**.

Not adopted for now; the main strategy stays on **v6 equal-weight sizing (fixed amount + liquidity cap)**. (Validation script: `quadrant_position_sizing.py`)

---
