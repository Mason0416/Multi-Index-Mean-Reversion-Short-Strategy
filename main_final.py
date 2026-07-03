"""最終策略完整回測（Gap -3%~4% 濾網版）。

策略：三指數（TX, TAIEX, TPEx）AND「開低走高」當日 → 隔日放空當日強勢股
  - TX、TAIEX 用日線 open 判斷 region；
    TPEx 改用開盤後 09:07:00 的 5 秒盤中價判斷 region（見 3.11 開盤時間優化）。
  - 強勢股：當日漲幅 8%~9.5%（排除接近漲停）
  - 市值 ≤ 100 億、周轉率 ≥ 0.5%、可現股當沖賣
  - 開盤 Gap 濾網：隔日開盤 Gap =（T+1 日 open − T 日 close）/ T 日 close，
    只有 -3% <= Gap < 4% 才進場，否則跳過（見 3.12 開盤 Gap 區間分析）。
  - 進場：隔日開盤放空；出場：隔日收盤回補
  - 停損 9%（前日收盤 × 1.09 為基準）、單邊滑價 0.15%、手續費六折+當沖稅二折
  - 倉位（開盤量調整，見 3.13 倉位管理 Grid Search）：
      下單金額 = 100,000 × min(1, 當日量 / 前20日均量)，
      並不超過 當日量 × 開盤價 × 0.5%；股數 = 無條件捨去(金額 / 進場價)

cache-only 執行：個股日線與 TPEx 5 秒資料皆讀本地快取，不重抓 API。

輸出：兩管道（可現股當沖賣 / 可資券沖）摘要對比表、各自逐年拆解，
以及各自的資金曲線與逐年總損益圖（output/final_equity_curve_class{1,3}.png、
output/final_yearly_class{1,3}.png）。所有參數見 index_region_backtest.py 最上方常數。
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
GAP_FILTER_LO = -0.03           # 開盤 Gap 濾網下限（含）
GAP_FILTER_HI = 0.04             # 開盤 Gap 濾網上限（不含）

# 倉位（開盤量調整，取自 3.13 Grid Search 的中庸最佳組合）
POSITION_BASE = 100_000          # 基準金額（元/筆）
POSITION_AVG_DAYS = 20           # 參考均量天數 N
POSITION_CAP_FRAC = 0.005        # 開盤量上限係數（0.5%）


def get_index_frames(api) -> dict:
    """取得 SIGNAL_COMBO 三個指數的日線（TX 用期貨、其餘用指數）。

    Args:
        api: DataLoader 實例。

    Returns:
        dict[name -> OHLCV DataFrame]。
    """
    frames = {"TX": get_tx_data(irb.START_DATE, irb.END_DATE)}
    for name in irb.SIGNAL_COMBO:
        if name == "TX":
            continue
        frames[name] = irb.get_index_ohlcv(api, name, irb.START_DATE, irb.END_DATE)
    return frames


def get_final_events(api, data: dict) -> pd.DataFrame:
    """重建最終策略的觸發事件 (date, stock_id)。

    條件：SIGNAL_COMBO 全部「開低走高」、強勢股漲幅 [MIN, MAX]、可現股當沖賣、
    市值 <= MARKET_VALUE_THRESHOLD、周轉率 >= TURNOVER_THRESHOLD。

    Args:
        api: DataLoader 實例。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（date, stock_id），依日期排序。
    """
    gains = irb.build_all_gains(data)
    susp = get_day_trading_suspension(irb.START_DATE, irb.END_DATE)
    ev = filter_day_trading_eligible(
        irb.strong_events(gains, irb.STRONG_STOCK_MIN, irb.STRONG_STOCK_MAX),
        susp)

    frames = get_index_frames(api)

    # TPEx 改用 09:07:00 的 5 秒盤中價算 region（cache-only 讀 data/tpex_5sec/）；
    # TX、TAIEX 維持日線 open。
    tpex_df = frames["TPEx"]
    trading_dates = [d for d in tpex_df.index
                     if pd.Timestamp(irb.START_DATE) <= d
                     <= pd.Timestamp(irb.END_DATE)]
    opens = tta.build_timepoint_opens(trading_dates)
    if TPEX_OBSERVE_TIME not in opens.columns:
        raise ValueError(
            f"5 秒快取缺少 {TPEX_OBSERVE_TIME} 切片，無法建立 TPEx region。")

    kdzg = []
    for name in irb.SIGNAL_COMBO:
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
    ev = ev[(ev["market_value"] <= irb.MARKET_VALUE_THRESHOLD)
            & (ev["turnover"] >= irb.TURNOVER_THRESHOLD)]
    return ev[["date", "stock_id"]].sort_values(
        ["date", "stock_id"]).reset_index(drop=True)


# 活躍比例調整後 Sharpe 的正式定義在 index_region_backtest，此處沿用（單一來源）。
# 倉位/Gap/停損整合的交易建構見 irb._build_trades_position。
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
    plt.title("最終策略 資金曲線（三指數AND 開低走高 × 強勢股隔日放空）")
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


def margin_ok_keys(events: pd.DataFrame, api) -> set:
    """回傳事件中「可資券沖」(事件日 ShortSaleLimit > 0) 的 (event_date, sid) 集合。

    沿用 index_region_backtest 的融券限額載入（data/margin/ 快取，缺才打 API）。

    Args:
        events: 事件 (date, stock_id)。
        api: DataLoader 實例。

    Returns:
        set of (pd.Timestamp, str)。
    """
    stock_ids = sorted(events["stock_id"].astype(str).unique())
    short_dict = irb._load_short_limit_multiple(  # noqa: SLF001
        api, stock_ids, irb.START_DATE, irb.END_DATE)
    keys = set()
    for _, row in events.iterrows():
        sid = str(row["stock_id"])
        d = pd.Timestamp(row["date"])
        sl = short_dict.get(sid)
        if (sl is not None and not sl.empty and d in sl.index
                and float(sl.loc[d, "ShortSaleLimit"]) > 0):
            keys.add((d, sid))
    return keys


def class_stats(trades: pd.DataFrame, trading_days: pd.DatetimeIndex) -> dict:
    """單一分類的完整績效（含逐筆/調整後 Sharpe 與逐年為正比例）。

    Args:
        trades: 該分類交易（含 event_date, date, pnl）。
        trading_days: 全市場交易日曆（調整後 Sharpe 分母）。

    Returns:
        compute_stats 欄位 + adj_sharpe + pos_years（'X/Y' 字串）。
    """
    ordered = trades.sort_values(["date", "stock_id"])  # 穩定順序，回撤可重現
    base = irb.compute_stats(ordered)
    daily = (ordered.groupby("event_date")["pnl"].sum()
             if not ordered.empty else pd.Series(dtype=float))
    if ordered.empty:
        pos_years = "0/0"
    else:
        yr = ordered.assign(
            year=pd.to_datetime(ordered["event_date"]).dt.year
        ).groupby("year")["pnl"].sum()
        pos_years = f"{int((yr > 0).sum())}/{len(yr)}"
    return {**base, "adj_sharpe": adjusted_sharpe(daily, len(trading_days)),
            "pos_years": pos_years}


def print_class_comparison(s1: dict, s3: dict) -> None:
    """印出「可現股當沖賣 vs 可資券沖」的摘要對比表。

    Args:
        s1: 可現股當沖賣的 class_stats。
        s3: 可資券沖的 class_stats。
    """
    print("\n" + "=" * 56)
    print("最終策略分類對比（可現股當沖賣 vs 可資券沖）")
    print("=" * 56)
    print(f"{'指標':<14}| {'可現股當沖賣':>14} | {'可資券沖':>14}")
    print("-" * 56)
    rows = [
        ("交易筆數", f"{s1['n_trades']}", f"{s3['n_trades']}"),
        ("觸發天數", f"{s1['n_days']}", f"{s3['n_days']}"),
        ("總損益", f"{s1['total_pnl']:,.0f}", f"{s3['total_pnl']:,.0f}"),
        ("勝率", f"{s1['win_rate']:.2%}", f"{s3['win_rate']:.2%}"),
        ("逐筆年化Sharpe", f"{s1['sharpe']:.4f}", f"{s3['sharpe']:.4f}"),
        ("調整後Sharpe", f"{s1['adj_sharpe']:.4f}", f"{s3['adj_sharpe']:.4f}"),
        ("最大回撤", f"{s1['max_drawdown']:,.0f}", f"{s3['max_drawdown']:,.0f}"),
        ("逐年為正", s1["pos_years"], s3["pos_years"]),
    ]
    for name, a, b in rows:
        print(f"{name:<14}| {a:>14} | {b:>14}")


def main() -> None:
    """執行最終策略並將「可現股當沖賣 / 可資券沖」分開回測、輸出對比。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")

    events = get_final_events(api, data)
    print(f"最終策略觸發事件：{len(events)} 筆")

    # 開盤量調整倉位 + Gap 濾網 + 前日收盤停損（一次建構）→ 全部即 Class 1
    trades = irb._build_trades_position(  # noqa: SLF001
        events, data, POSITION_BASE, POSITION_AVG_DAYS, POSITION_CAP_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT,
        gap_lo=GAP_FILTER_LO, gap_hi=GAP_FILTER_HI)
    trades = trades.sort_values(["date", "stock_id"]).reset_index(drop=True)
    trading_days = all_trading_days(data)

    # 分類：Class 1 = 可現股當沖賣（get_final_events 已過濾暫停，故全部符合）；
    #       Class 3 = 可資券沖（Class 1 中事件日 ShortSaleLimit > 0 者）。
    print(f"\n載入融券限額分類 {len(events)} 事件（data/margin/ 快取，缺才打 API）...")
    mk = margin_ok_keys(events, api)
    is_c3 = [(pd.Timestamp(ed), str(sid)) in mk
             for ed, sid in zip(trades["event_date"], trades["stock_id"])]
    trades_c1 = trades
    trades_c3 = trades[pd.Series(is_c3, index=trades.index)].reset_index(drop=True)
    print(f"可現股當沖賣：{len(trades_c1)} 筆；可資券沖：{len(trades_c3)} 筆")

    s1 = class_stats(trades_c1, trading_days)
    s3 = class_stats(trades_c3, trading_days)
    print_class_comparison(s1, s3)

    # 逐年拆解（兩類分開）+ 圖
    for label, tr, eq_png, yr_png in [
        ("可現股當沖賣（Class 1）", trades_c1,
         "final_equity_curve_class1.png", "final_yearly_class1.png"),
        ("可資券沖（Class 3）", trades_c3,
         "final_equity_curve_class3.png", "final_yearly_class3.png"),
    ]:
        print(f"\n【{label}】", end="")
        yearly = print_yearly(tr, trading_days)
        plot_equity(tr, os.path.join(OUTPUT_DIR, eq_png))
        plot_yearly(yearly, os.path.join(OUTPUT_DIR, yr_png))


if __name__ == "__main__":
    main()
