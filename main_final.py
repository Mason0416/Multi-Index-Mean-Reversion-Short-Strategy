"""最終策略完整回測（v7：TX AND TPEx、Gap -3%~不限、連續函數市值分級倉位）。

策略：TX AND TPEx「開低走高」當日 → 隔日放空當日強勢股
  - TX 用日線 open 判斷 region；
    TPEx 改用開盤後 09:07:00 的 5 秒盤中價判斷 region（見 3.11 開盤時間優化）。
  - v6 移除 TAIEX（index_ablation.py：TAIEX 與 TX 高度相關、加入反而稀釋樣本）。
  - 強勢股：當日漲幅 5%~9.5%
  - 市值 ≤ 200 億、周轉率 ≥ 1%、可現股當沖賣
  - 開盤 Gap 濾網：-3% ~ 不限（下限 -3%、無上限）
  - 進場：隔日開盤放空；出場：隔日收盤回補
  - 停損 9%（前日收盤 × 1.09 為基準）、單邊滑價 0.15%、手續費六折+當沖稅二折
  - 倉位（v7：連續函數市值分級，見 CHANGELOG v7 與 README §3.18）：
      倍數 = min(2.0, max(0.3, 市值(億)/100))
      下單金額 = min(100萬 × 1.536 × 倍數, 當日量 × 開盤價 × 10%)
      股數 = 無條件捨去(金額 / 進場價)，< 1 股略過
      （下單金額與市值成正比、封頂2倍、下限0.3倍；1.536 為報酬中性校準常數）

cache-only 執行：個股日線與 TPEx 5 秒資料皆讀本地快取，不重抓 API。

輸出：摘要（含 Calmar）、逐年拆解表，以及資金曲線與逐年總損益圖
（output/final_equity_curve.png、output/final_yearly.png）。
"""

import os

import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import index_region_backtest as irb
import tpex_timing_analysis as tta
from data_loader import (
    calc_turnover,
    get_day_trading_suspension,
    get_tx_data,
    load_market_value_multiple,
)
from market_scanner import filter_day_trading_eligible


plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang TC", "Heiti TC", "STHeiti", "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"
TPEX_OBSERVE_TIME = "09:07:00"   # TPEx region 改用開盤後此時間點的 5 秒盤中價

# 指數訊號組合（v6：移除 TAIEX，見 index_ablation.py — TAIEX 與 TX 高度相關，
# 加入反而稀釋樣本並降低 Calmar）
SIGNAL_COMBO = ["TX", "TPEx"]

# 濾網（取自 filter_grid.py 探索後選定；漲幅上限固定 irb.STRONG_STOCK_MAX=9.5%）
STRONG_STOCK_MIN = 0.05                      # 漲幅下限 5%
MARKET_VALUE_THRESHOLD = 20_000_000_000      # 市值上限 200 億（= 200 × 1e8）
TURNOVER_THRESHOLD = 0.01                    # 周轉率下限 1%

# 開盤 Gap 濾網：-3% ~ 不限（下限 -3%、無上限）
GAP_LO = -0.03
GAP_HI = float("inf")

# 倉位（v7：連續函數市值分級 + 開盤成交額流動性上限）
POSITION_BASE = 1_000_000        # 基準金額（元/筆）
POSITION_VOL_FRAC = 0.10         # 開盤成交額可塞比例（流動性上限）
MCAP_REF = 100e8                 # 下單倍數 = 市值 / 100億
MCAP_MULT_LO = 0.3               # 倍數下限（避免極小市值股部位過小）
MCAP_MULT_HI = 2.0               # 倍數上限（避免超大市值股部位過大；=市值上限自然邊界）
MCAP_K = 1.536                   # 報酬中性校準常數（使平均下單金額 ≈ v6 的 98萬）


def get_index_frames(api) -> dict:
    """取得 TX / TAIEX / TPEx 三個指數的日線（TX 用期貨、其餘用指數）。

    固定提供三個指數（與 SIGNAL_COMBO 解耦），供最終策略與 index_ablation 共用；
    最終訊號實際採用哪些指數由 SIGNAL_COMBO 決定。

    Args:
        api: DataLoader 實例。

    Returns:
        dict[name -> OHLCV DataFrame]。
    """
    frames = {"TX": get_tx_data(irb.START_DATE, irb.END_DATE)}
    for name in ("TAIEX", "TPEx"):
        frames[name] = irb.get_index_ohlcv(api, name, irb.START_DATE, irb.END_DATE)
    return frames


def get_final_events(api, data: dict,
                     require_index_signal: bool = True) -> pd.DataFrame:
    """重建策略的觸發事件 (date, stock_id)。

    條件：強勢股漲幅 [MIN, MAX]、可現股當沖賣、市值 <= 門檻、周轉率 >= 門檻；
    require_index_signal=True 時另要求 SIGNAL_COMBO 各指數當日皆「開低走高」
    （TPEx 用 09:07:00 盤中價），False 則不套用任何指數訊號。

    Args:
        api: DataLoader 實例。
        data: 個股 OHLCV 字典。
        require_index_signal: 是否要求 SIGNAL_COMBO AND 開低走高（預設 True）。

    Returns:
        DataFrame（date, stock_id），依日期排序。
    """
    gains = irb.build_all_gains(data)
    susp = get_day_trading_suspension(irb.START_DATE, irb.END_DATE)
    ev = filter_day_trading_eligible(
        irb.strong_events(gains, STRONG_STOCK_MIN, irb.STRONG_STOCK_MAX),
        susp)

    if require_index_signal:
        # TPEx 改用 09:07:00 的 5 秒盤中價算 region（cache-only）；TX、TAIEX 用日線 open。
        frames = get_index_frames(api)
        tpex_df = frames["TPEx"]
        trading_dates = [d for d in tpex_df.index
                         if pd.Timestamp(irb.START_DATE) <= d
                         <= pd.Timestamp(irb.END_DATE)]
        opens = tta.build_timepoint_opens(trading_dates)
        if TPEX_OBSERVE_TIME not in opens.columns:
            raise ValueError(
                f"5 秒快取缺少 {TPEX_OBSERVE_TIME} 切片，無法建立 TPEx region。")
        kdzg = []
        for name in SIGNAL_COMBO:
            if name == "TPEx":
                r = tta.tpex_regions_at(tpex_df, opens, TPEX_OBSERVE_TIME)
            else:
                r = irb.classify_regions(frames[name])
            kdzg.append(set(r[r == "開低走高"].index))
        sig_dates = set.intersection(*kdzg)
        ev = ev[ev["date"].isin(sig_dates)].copy()

    sids = sorted(ev["stock_id"].unique())
    mv = load_market_value_multiple(sids, irb.START_DATE, irb.END_DATE)
    turn = {sid: calc_turnover(data[sid], mv[sid])
            for sid in sids if sid in mv and sid in data}
    mv_vals, turn_vals = [], []
    for _, row in ev.iterrows():
        sid, d = row["stock_id"], row["date"]
        m = mv.get(sid)
        mv_vals.append(float(m.loc[d, "market_value"])
                       if (m is not None and d in m.index) else float("nan"))
        ts = turn.get(sid)
        turn_vals.append(float(ts.loc[d])
                         if (ts is not None and d in ts.index) else float("nan"))
    ev["market_value"] = mv_vals
    ev["turnover"] = turn_vals
    ev = ev[(ev["market_value"] <= MARKET_VALUE_THRESHOLD)
            & (ev["turnover"] >= TURNOVER_THRESHOLD)]
    return ev[["date", "stock_id", "market_value"]].sort_values(
        ["date", "stock_id"]).reset_index(drop=True)


def build_final_trades(events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """v7 交易建構：連續函數市值分級倉位 + Gap 濾網 + 前日收盤停損。

    倉位：倍數 = clip(市值/100億, 0.3, 2.0)；
    下單金額 = min(100萬 × 1.536 × 倍數, 當日量 × 開盤價 × 10%)；
    股數 = 無條件捨去(金額 / 進場價)，< 1 股略過。其餘（進出場/停損/成本）同 v6。

    Args:
        events: get_final_events 輸出（含 date, stock_id, market_value）。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl）。
    """
    records = []
    for _, row in events.iterrows():
        event_date = pd.Timestamp(row["date"])
        stock_id = str(row["stock_id"])
        df = data.get(stock_id)
        if df is None:
            continue
        pos = df.index.searchsorted(event_date, side="right")
        if pos >= len(df.index):
            continue
        prev_close = irb._prev_close(df, pos)  # noqa: SLF001
        bar = df.loc[df.index[pos]]
        open_ = float(bar["open"])
        high = float(bar["high"])
        close = float(bar["close"])
        if open_ <= 0 or close <= 0 or prev_close != prev_close or prev_close <= 0:
            continue
        if (open_ - prev_close) / prev_close < GAP_LO:      # Gap -3%~不限
            continue

        mult = min(MCAP_MULT_HI,
                   max(MCAP_MULT_LO, float(row["market_value"]) / MCAP_REF))
        amount = min(POSITION_BASE * MCAP_K * mult,
                     irb._bar_volume(bar) * open_ * POSITION_VOL_FRAC)  # noqa: SLF001
        entry = open_ * (1 - irb.SLIPPAGE_PCT)
        shares = int(amount / entry)
        if shares < 1:
            continue
        stop_price = prev_close * (1 + irb.STOP_LOSS_PCT)
        exit_price = (stop_price if high >= stop_price
                      else close * (1 + irb.SLIPPAGE_PCT))
        gross = (entry - exit_price) * shares
        cost = ((entry + exit_price) * shares * irb.FEE_RATE
                + entry * shares * irb.EFFECTIVE_TAX_RATE)
        records.append({"event_date": event_date, "date": df.index[pos],
                        "stock_id": stock_id, "pnl": float(gross - cost)})
    return pd.DataFrame(records,
                        columns=["event_date", "date", "stock_id", "pnl"])


# 活躍比例調整後 Sharpe 的正式定義在 index_region_backtest，此處沿用（單一來源）。
adjusted_sharpe = irb.adjusted_sharpe


def print_yearly(trades: pd.DataFrame,
                 trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """印出逐年拆解表（含調整後Sharpe）並回傳逐年彙總（供繪圖）。

    每年的調整後Sharpe以「該年有交易天數 / 該年全市場交易天數」年化。
    每日損益以 event_date（訊號日）彙總，每個訊號日對應唯一隔日交易，
    故有交易天數與「觸發天數」一致。

    Args:
        trades: 含 event_date / pnl 的交易明細。
        trading_days: 全市場交易日曆（用於算各年總交易天數）。

    Returns:
        DataFrame（year, total）。
    """
    year_total = pd.Series(trading_days).dt.year.value_counts().to_dict()

    t = trades.copy()
    t["year"] = pd.to_datetime(t["event_date"]).dt.year
    print("\n逐年拆解（含調整後Sharpe）：")
    print(f"{'年份':<6}| {'觸發天數':>6} | {'交易筆數':>6} | {'總損益':>11} | "
          f"{'勝率':>7} | {'調整後Sharpe':>11}")
    print("-" * 66)
    rows = []
    for year, g in t.groupby("year"):
        pnl = g["pnl"]
        daily = g.groupby("event_date")["pnl"].sum()
        adj = adjusted_sharpe(daily, int(year_total.get(int(year), 0)))
        print(f"{year:<6}| {g['event_date'].nunique():>6} | {len(pnl):>6} | "
              f"{pnl.sum():>11,.0f} | {(pnl > 0).mean():>6.2%} | {adj:>11.4f}")
        rows.append({"year": str(year), "total": float(pnl.sum())})
    return pd.DataFrame(rows)


def plot_equity(trades: pd.DataFrame, out_path: str) -> None:
    """畫最終策略資金曲線。"""
    equity = trades.set_index("date")["pnl"].cumsum()
    plt.figure(figsize=(12, 6))
    plt.plot(equity.index, equity.values, color="tab:blue")
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.title("最終策略 資金曲線（TX AND TPEx 開低走高 × 強勢股隔日放空）")
    plt.xlabel("date")
    plt.ylabel("累積損益（元）")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"[plot] 已存 {out_path}")


def plot_yearly(yearly: pd.DataFrame, out_path: str) -> None:
    """畫最終策略逐年總損益長條圖（正綠負紅）。"""
    colors = ["tab:green" if v >= 0 else "tab:red" for v in yearly["total"]]
    plt.figure(figsize=(12, 6))
    plt.bar(yearly["year"], yearly["total"], color=colors)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.title("最終策略 逐年總損益")
    plt.xlabel("年份")
    plt.ylabel("總損益（元）")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"[plot] 已存 {out_path}")


def all_trading_days(data: dict) -> pd.DatetimeIndex:
    """由個股日線的日期聯集建立市場交易日曆（限研究區間）。

    每個市場交易日至少有一檔股票有資料，故所有個股日期的聯集即完整市場日曆。
    純讀已載入的 data，不打 API。

    Args:
        data: 個股 OHLCV 字典。

    Returns:
        排序後的交易日 DatetimeIndex（START_DATE ~ END_DATE）。
    """
    days = set()
    for df in data.values():
        days.update(df.index)
    lo, hi = pd.Timestamp(irb.START_DATE), pd.Timestamp(irb.END_DATE)
    return pd.DatetimeIndex(sorted(d for d in days if lo <= d <= hi))


def print_final_summary(trades: pd.DataFrame,
                        trading_days: pd.DatetimeIndex) -> None:
    """印出最終策略摘要（含 Calmar = 總損益 / |最大回撤|）。

    Args:
        trades: 最終策略交易（含 event_date, date, pnl）。
        trading_days: 全市場交易日曆（調整後 Sharpe 分母）。
    """
    ordered = trades.sort_values(["date", "stock_id"])
    s = irb.compute_stats(ordered)
    daily = (ordered.groupby("event_date")["pnl"].sum()
             if not ordered.empty else pd.Series(dtype=float))
    adj = adjusted_sharpe(daily, len(trading_days))
    dd = s["max_drawdown"]
    calmar = (s["total_pnl"] / abs(dd)) if dd != 0 else float("nan")

    print("\n" + "=" * 56)
    print(f"最終策略摘要 v7（{' AND '.join(SIGNAL_COMBO)} 開低走高；"
          f"漲幅≥{STRONG_STOCK_MIN:.0%} × 市值≤{MARKET_VALUE_THRESHOLD / 1e8:.0f}億"
          f" × 周轉≥{TURNOVER_THRESHOLD:.0%} × Gap {GAP_LO:.0%}~不限；連續市值倉位）")
    print("=" * 56)
    print(f"交易筆數：{s['n_trades']}")
    print(f"觸發天數：{s['n_days']}")
    print(f"總損益：{s['total_pnl']:,.0f}")
    print(f"勝率：{s['win_rate']:.2%}")
    print(f"逐筆年化Sharpe：{s['sharpe']:.4f}")
    print(f"調整後Sharpe：{adj:.4f}")
    print(f"最大回撤：{s['max_drawdown']:,.0f}")
    print(f"Calmar（總損益/|最大回撤|）："
          f"{'NaN' if calmar != calmar else f'{calmar:.2f}'}")


def main() -> None:
    """執行最終策略 v7（TX AND TPEx、Gap -3%~不限、連續市值倉位）並輸出摘要、逐年與圖。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    trading_days = all_trading_days(data)

    events = get_final_events(api, data)
    print(f"最終策略觸發事件：{len(events)} 筆")

    # 連續函數市值分級倉位 + 前日收盤停損 + Gap -3%~不限。
    trades = build_final_trades(events, data)
    trades = trades.sort_values(["date", "stock_id"]).reset_index(drop=True)

    print_final_summary(trades, trading_days)
    yearly = print_yearly(trades, trading_days)
    plot_equity(trades, os.path.join(OUTPUT_DIR, "final_equity_curve.png"))
    plot_yearly(yearly, os.path.join(OUTPUT_DIR, "final_yearly.png"))


if __name__ == "__main__":
    main()
