"""TPEx 開盤觀察時間點分析：09:00 / 09:05 / 09:10 的 region 對策略的影響。

研究問題
--------
櫃買指數（TPEx）的日線 open 是「開盤第一筆撮合價」，但開盤瞬間（09:00:00）
集合競價剛結束，價格可能尚未穩定；到 09:05、09:10 才逐漸反映真實買賣力。

本研究用 TaiwanStockEvery5SecondsIndex（data_id='TPExIndex'）的 5 秒資料，
分別取 09:00:00 / 09:05:00 / 09:10:00 三個時間點的 price 當作「TPEx 當日 open」，
重新計算 TPEx 的 region：

    開低 = 該時間點 price < 前一日收盤
    走高 = 當日真實收盤 close > 該時間點 price        （收盤隔日才知，回測用）

在「三指數 AND 開低走高」架構中，只替換 TPEx 的 region 來源
（TX、TAIEX 維持用各自的日線 open），其餘濾網與成本完全沿用既有策略：

    標的：漲幅 8~9.5%、市值 ≤ 100 億、周轉率 ≥ 0.5%、可現股當沖賣
    進出：隔日開盤放空、收盤回補，停損 9%、單邊滑價 0.15%

輸出三個時間點 vs「日線 open（baseline）」的對比表：
    時間點 | region 一致率 | 交易筆數 | 總損益 | 勝率 | Sharpe

並印出各版本的 region 分布差異。

執行：python tpex_timing_analysis.py
（首次會抓 5 秒資料並快取到 data/tpex_5sec/，之後直接讀快取。）
"""

import os
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import (
    calc_turnover,
    get_day_trading_suspension,
    get_tx_data,
    load_market_value_multiple,
)
from index_region_backtest import (
    DATA_DIR,
    END_DATE,
    MARKET_VALUE_THRESHOLD,
    OUTPUT_DIR,
    START_DATE,
    STRONG_STOCK_MIN,
    TURNOVER_THRESHOLD,
    build_all_gains,
    build_event_trades,
    classify_regions,
    compute_stats,
    get_index_ohlcv,
    get_loader,
    load_stock_data_cache_only,
    strong_events,
)
from market_scanner import filter_day_trading_eligible

# 5 秒資料設定
TPEX_5SEC_DATASET = "TaiwanStockEvery5SecondsIndex"
TPEX_5SEC_ID = "TPExIndex"              # 注意：不是 'TPEx'
TPEX_5SEC_DIR = os.path.join(DATA_DIR, "tpex_5sec")

WINDOW_START = "09:00:00"               # 只快取開盤後 10 分鐘
WINDOW_END = "09:10:00"
WINDOW_SECONDS = 600                     # 09:00:00 ~ 09:10:00 共 600 秒

# 掃描切片間隔（秒）。底層 5 秒資料不變，這裡只決定「每幾秒取一個觀察點」。
# 設 60 = 每 1 分鐘一個切片（09:00, 09:01, ..., 09:10，共 11 點）；設 5 即回到 5 秒。
SCAN_STEP_SECONDS = 60
STEP_LABEL = ("1 分鐘" if SCAN_STEP_SECONDS == 60
              else f"{SCAN_STEP_SECONDS} 秒")


def _gen_timepoints(step: int = SCAN_STEP_SECONDS) -> list:
    """產生 09:00:00 ~ 09:10:00 之間、每 step 秒一個切片的時間字串。"""
    base = pd.Timestamp("2000-01-01 09:00:00")
    n = WINDOW_SECONDS // step + 1
    return [(base + pd.Timedelta(seconds=step * k)).strftime("%H:%M:%S")
            for k in range(n)]


ALL_TIMEPOINTS = _gen_timepoints()          # 全部切片（掃描用）
ANCHORS = ["09:00:00", "09:05:00", "09:10:00"]  # 三個代表性錨點（分布對照用）

# 高原區判定參數
MIN_PLATEAU_SECONDS = max(2 * SCAN_STEP_SECONDS, 30)  # 「連續穩定」至少橫跨的秒數
PLATEAU_FRAC = 0.8                       # 視為高原的門檻＝峰值 Sharpe 的此比例

REGIONS = ["開高走高", "開高走低", "開低走高", "開低走低"]


# ============================ 步驟 1：5 秒資料抓取 + 快取 ============================
def _csv_path(d: pd.Timestamp) -> str:
    """單日 5 秒快取檔路徑。"""
    return os.path.join(TPEX_5SEC_DIR, f"{d.strftime('%Y-%m-%d')}.csv")


def _fetch_5sec_day(api, day: str) -> pd.DataFrame:
    """抓取單一交易日的 TPExIndex 5 秒資料，並裁到 09:00:00~09:10:00。

    注意：此資料集每次只回傳「一天」，故不可帶 end_date（DataLoader 會報錯
    "the dataset ... size is too large, we only send one day data"）。

    Args:
        api: DataLoader 實例。
        day: 交易日（YYYY-MM-DD）。

    Returns:
        含 time/price 的 DataFrame（已裁到開盤 10 分鐘）；無資料回空表。
    """
    raw = api.get_data(dataset=TPEX_5SEC_DATASET, data_id=TPEX_5SEC_ID,
                       start_date=day)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["time", "price"])
    t = raw["time"].astype(str)
    mask = (t >= WINDOW_START) & (t <= WINDOW_END)
    return raw.loc[mask, ["time", "price"]].sort_values("time").copy()


def cache_tpex_5sec(api, trading_dates: list) -> None:
    """確保 trading_dates 每日的開盤 10 分鐘 5 秒資料都已快取（缺才打 API）。

    此資料集每次 API 只回傳一天，故逐日抓取；已有快取的日子直接略過。
    無 5 秒資料的交易日會寫入空檔（header-only）當作標記，避免每次重抓。

    Args:
        api: DataLoader 實例。
        trading_dates: 需要的交易日清單（pd.Timestamp）。
    """
    os.makedirs(TPEX_5SEC_DIR, exist_ok=True)
    missing = [d for d in trading_dates if not os.path.exists(_csv_path(d))]
    if not missing:
        print("5 秒資料：全部命中快取，未打 API。")
        return

    print(f"5 秒資料：{len(missing)} 天待抓取（逐日 API，含 0.3s 間隔）...")
    for i, d in enumerate(missing, start=1):
        day = d.strftime("%Y-%m-%d")
        try:
            g = _fetch_5sec_day(api, day)
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] {day} 5 秒資料抓取失敗：{exc}")
            g = pd.DataFrame(columns=["time", "price"])
        # 無資料也寫空檔當標記，避免下次重抓
        g.to_csv(_csv_path(d), index=False)
        time.sleep(0.3)
        if i % 200 == 0:
            print(f"  5 秒資料抓取進度：{i}/{len(missing)}（最新 {day}）")
    print(f"5 秒資料：本次新抓 {len(missing)} 天完成。")


def build_timepoint_opens(trading_dates: list) -> pd.DataFrame:
    """從 5 秒快取建立各交易日在 ALL_TIMEPOINTS 各切片的 price 寬表。

    Args:
        trading_dates: 交易日清單（pd.Timestamp）。

    Returns:
        DataFrame，index=date，欄位為 ALL_TIMEPOINTS（缺資料為 NaN）。
    """
    rows = {}
    for d in trading_dates:
        path = _csv_path(d)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        rows[d] = dict(zip(df["time"].astype(str), df["price"].astype(float)))

    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.to_datetime(out.index)
    return out.reindex(columns=ALL_TIMEPOINTS).sort_index()


# ============================ 步驟 2：各時間點的 TPEx region ============================
def tpex_regions_at(tpex_df: pd.DataFrame, opens: pd.DataFrame,
                    timepoint: str) -> pd.Series:
    """以某時間點的 5 秒 price 當作 TPEx 當日 open，重算 region。

    open  = 該時間點 price（5 秒）
    close = 當日真實收盤（日線）
    prev_close = 前一日真實收盤（classify_regions 內以 close.shift(1) 取得）

    缺 5 秒資料的日子 open=NaN，region 會是 NaN，自然被排除（該日略過）。

    Args:
        tpex_df: TPEx 日線標準 OHLC（index=date，含 open/high/low/close）。
        opens: build_timepoint_opens 輸出。
        timepoint: TIMEPOINTS 之一。

    Returns:
        每日 region 序列（index=date）。
    """
    df = tpex_df.copy()
    df["open"] = opens[timepoint].reindex(df.index).astype(float)
    return classify_regions(df)


def region_agreement(baseline: pd.Series, other: pd.Series) -> float:
    """計算 other 與 baseline 在「兩者皆有定義」日子上的 region 一致率。"""
    both = baseline.notna() & other.reindex(baseline.index).notna()
    if not both.any():
        return float("nan")
    b = baseline[both]
    o = other.reindex(baseline.index)[both]
    return float((b.values == o.values).mean())


def print_region_distribution(versions: dict) -> None:
    """印出各版本 TPEx region 的分布（筆數）差異。

    Args:
        versions: dict[版本標籤 -> region 序列]。
    """
    print("\n" + "=" * 72)
    print("TPEx region 分布差異（各版本 open 來源不同）")
    print("=" * 72)
    header = f"{'版本':<18}|" + "".join(f"{r:>9}" for r in REGIONS) + f"{'有效日':>8}"
    print(header)
    print("-" * len(header))
    for label, regions in versions.items():
        counts = regions.value_counts()
        cells = "".join(f"{int(counts.get(r, 0)):>9}" for r in REGIONS)
        valid = int(regions.notna().sum())
        print(f"{label:<18}|{cells}{valid:>8}")


# ============================ 步驟 3：濾網事件 + 回測 ============================
def build_filtered_events(all_gains: pd.DataFrame, suspension_df: pd.DataFrame,
                          data: dict, backbone_dates: set,
                          mv_cap: float, turn_min: float) -> pd.DataFrame:
    """建立通過所有「個股層級」濾網的事件集（與 TPEx 時間點無關）。

    濾網：漲幅 8~9.5%（strong_events）、可現股當沖賣（未暫停）、
    市值 ≤ mv_cap、周轉率 ≥ turn_min。先以 backbone_dates（TX∩TAIEX 開低走高）
    收斂事件範圍，再算市值/周轉率，兼顧正確性與效率。

    Args:
        all_gains: build_all_gains 輸出。
        suspension_df: 暫停當沖名單。
        data: 個股 OHLCV 字典。
        backbone_dates: TX 與 TAIEX 皆為開低走高的日期集合。
        mv_cap / turn_min: 市值上限、周轉率下限。

    Returns:
        DataFrame（date, stock_id），已通過全部個股層級濾網。
    """
    ev = strong_events(all_gains, STRONG_STOCK_MIN)         # 漲幅 8~9.5%
    ev = filter_day_trading_eligible(ev, suspension_df)     # 可現股當沖賣
    ev = ev[ev["date"].isin(backbone_dates)].copy()         # 收斂到 TX∩TAIEX
    if ev.empty:
        return ev[["date", "stock_id"]]

    stock_ids = sorted(ev["stock_id"].unique())
    mv_dict = load_market_value_multiple(stock_ids, START_DATE, END_DATE)
    turnover_by_stock = {
        sid: calc_turnover(data[sid], mv_dict[sid])
        for sid in stock_ids if sid in mv_dict and sid in data
    }
    mv_vals, turn_vals = [], []
    for _, row in ev.iterrows():
        sid, d = row["stock_id"], row["date"]
        mv = mv_dict.get(sid)
        mv_vals.append(float(mv.loc[d, "market_value"])
                       if (mv is not None and d in mv.index) else np.nan)
        ts = turnover_by_stock.get(sid)
        turn_vals.append(float(ts.loc[d])
                         if (ts is not None and d in ts.index) else np.nan)
    ev["market_value"] = mv_vals
    ev["turnover"] = turn_vals
    ev = ev[(ev["market_value"] <= mv_cap) & (ev["turnover"] >= turn_min)]
    return ev[["date", "stock_id"]].reset_index(drop=True)


# ============================ 121 切片全掃描 + 高原區偵測 ============================
def scan_timepoints(tpex_df: pd.DataFrame, opens: pd.DataFrame,
                    all_trades: pd.DataFrame,
                    baseline_regions: pd.Series) -> pd.DataFrame:
    """對 ALL_TIMEPOINTS 每個切片各跑一次回測，回傳逐切片績效。

    Args:
        tpex_df: TPEx 日線標準 OHLC。
        opens: build_timepoint_opens 輸出（121 欄）。
        all_trades: 通過濾網事件的隔日放空交易（build_event_trades 輸出）。
        baseline_regions: 日線 open 版本的 TPEx region（算一致率用）。

    Returns:
        DataFrame，每列一個切片：time, n_trades, n_days, total_pnl,
        win_rate, sharpe, agreement。
    """
    recs = []
    for tp in ALL_TIMEPOINTS:
        regions = tpex_regions_at(tpex_df, opens, tp)
        kdzg = set(regions[regions == "開低走高"].index)
        sub = all_trades[all_trades["event_date"].isin(kdzg)]
        s = compute_stats(sub.sort_values("date"))
        recs.append({
            "time": tp,
            "n_trades": s["n_trades"], "n_days": s["n_days"],
            "total_pnl": s["total_pnl"], "win_rate": s["win_rate"],
            "sharpe": s["sharpe"],
            "agreement": region_agreement(baseline_regions, regions),
        })
    return pd.DataFrame(recs)


def longest_run_above(values: np.ndarray, thr: float) -> tuple:
    """找出 values 中「連續 >= thr」的最長區段。

    Args:
        values: 數值陣列。
        thr: 門檻。

    Returns:
        (start_idx, end_idx)（含兩端）；若無任何點 >= thr 回 (None, None)。
    """
    best_start, best_end, best_len = None, None, 0
    start = None
    for i, v in enumerate(values):
        if v >= thr:
            if start is None:
                start = i
            if i - start + 1 > best_len:
                best_start, best_end, best_len = start, i, i - start + 1
        else:
            start = None
    return best_start, best_end


def detect_plateau(scan: pd.DataFrame, frac: float = PLATEAU_FRAC) -> dict:
    """偵測 Sharpe 曲線的高原區（連續維持在峰值 frac 比例以上的最長區段）。

    Args:
        scan: scan_timepoints 輸出。
        frac: 高原門檻＝峰值 Sharpe 的此比例。

    Returns:
        dict：peak_sharpe, peak_time, thr, start_time, end_time,
        duration_sec, n_slices, avg_sharpe, is_stable（是否橫跨 >= 30 秒）。
    """
    # 無交易的退化切片（如 09:00:00 參考價）以 -inf 屏蔽，不參與峰值/高原判定
    sharpes = scan["sharpe"].to_numpy().astype(float)
    if "n_trades" in scan.columns:
        sharpes = np.where(scan["n_trades"].to_numpy() > 0, sharpes, -np.inf)
    peak_idx = int(np.argmax(sharpes))
    peak = float(sharpes[peak_idx])
    thr = peak * frac if peak > 0 else peak
    start, end = longest_run_above(sharpes, thr)

    if start is None:
        return {"peak_sharpe": peak, "peak_time": scan["time"].iloc[peak_idx],
                "thr": thr, "start_time": None, "end_time": None,
                "duration_sec": 0, "n_slices": 0, "avg_sharpe": float("nan"),
                "is_stable": False}

    duration = (end - start) * SCAN_STEP_SECONDS
    return {
        "peak_sharpe": peak,
        "peak_time": scan["time"].iloc[peak_idx],
        "thr": thr,
        "start_time": scan["time"].iloc[start],
        "end_time": scan["time"].iloc[end],
        "start_idx": start, "end_idx": end,
        "duration_sec": duration,
        "n_slices": end - start + 1,
        "avg_sharpe": float(sharpes[start:end + 1].mean()),
        "is_stable": duration >= MIN_PLATEAU_SECONDS,
    }


def plot_timing_heatmap(scan: pd.DataFrame, plateau: dict,
                        baseline_sharpe: float, out_path: str) -> None:
    """畫「Sharpe vs 開盤時間（121 切片）」折線 + 熱力色帶，標出高原區。

    Args:
        scan: scan_timepoints 輸出。
        plateau: detect_plateau 輸出。
        baseline_sharpe: 日線 open 版本的 Sharpe（畫水平參考線）。
        out_path: 圖檔輸出路徑。
    """
    times = scan["time"].tolist()
    sharpes = scan["sharpe"].to_numpy()
    x = np.arange(len(times))

    fig, (ax_line, ax_heat) = plt.subplots(
        2, 1, figsize=(16, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]})

    # 上：折線 + 散點（顏色＝Sharpe）
    ax_line.plot(x, sharpes, color="steelblue", lw=1.3, zorder=2)
    ax_line.scatter(x, sharpes, c=sharpes, cmap="viridis", s=20, zorder=3)
    ax_line.axhline(baseline_sharpe, color="gray", ls="--", lw=1,
                    label=f"Daily open baseline = {baseline_sharpe:.2f}")
    if plateau["start_time"] is not None:
        ax_line.axvspan(plateau["start_idx"], plateau["end_idx"],
                        color="orange", alpha=0.18,
                        label=(f"Plateau {plateau['start_time']}–"
                               f"{plateau['end_time']}"
                               f" ({plateau['duration_sec']}s, "
                               f"avg={plateau['avg_sharpe']:.2f})"))
        ax_line.axhline(plateau["thr"], color="orange", ls=":", lw=1)
    peak_i = int(np.argmax(sharpes))
    ax_line.scatter([peak_i], [sharpes[peak_i]], color="red", s=60, zorder=4,
                    label=f"Peak {plateau['peak_time']} = {plateau['peak_sharpe']:.2f}")
    ax_line.set_ylabel("Sharpe (annualized)")
    ax_line.set_title(f"TPEx open 09:00:00–09:10:00: next-day short Sharpe by region "
                      f"read at each {SCAN_STEP_SECONDS}-second slice")
    ax_line.legend(loc="best", fontsize=9)
    ax_line.grid(True, alpha=0.3)

    # 下：一維熱力色帶
    ax_heat.imshow(sharpes[None, :], aspect="auto", cmap="viridis",
                   extent=[-0.5, len(times) - 0.5, 0, 1])
    ax_heat.set_yticks([])
    ax_heat.set_xlabel("Time after the open")

    # x 軸大約每分鐘標一格（切片越細，標籤越疏）
    tick_every = max(1, round(60 / SCAN_STEP_SECONDS))
    tick_idx = list(range(0, len(times), tick_every))
    ax_heat.set_xticks(tick_idx)
    ax_heat.set_xticklabels([times[i] for i in tick_idx], rotation=45,
                            ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def main() -> None:
    """主流程：抓 5 秒 → 121 切片全掃描 → 熱力圖 + 高原區 → 結論。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    api = get_loader()

    # --- 個股、指數、濾網基礎資料 ---
    data = load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    all_gains = build_all_gains(data)
    suspension_df = get_day_trading_suspension(START_DATE, END_DATE)

    tx_df = get_tx_data(START_DATE, END_DATE)
    taiex_df = get_index_ohlcv(api, "TAIEX", START_DATE, END_DATE)
    tpex_df = get_index_ohlcv(api, "TPEx", START_DATE, END_DATE)

    # TX / TAIEX 用日線 open 的 region（固定不變）
    tx_regions = classify_regions(tx_df)
    taiex_regions = classify_regions(taiex_df)
    tpex_regions_daily = classify_regions(tpex_df)  # baseline：日線 open

    # --- 步驟 1：抓取並快取 5 秒開盤資料（限定研究區間）---
    trading_dates = [d for d in tpex_df.index
                     if pd.Timestamp(START_DATE) <= d <= pd.Timestamp(END_DATE)]
    print(f"\nTPEx 交易日（{START_DATE}~{END_DATE}）：{len(trading_dates)} 天")
    cache_tpex_5sec(api, trading_dates)
    opens = build_timepoint_opens(trading_dates)
    valid_anchor = {tp: int(opens[tp].notna().sum()) for tp in ANCHORS}
    print(f"5 秒開盤表：{len(opens)} 天有資料，{len(ALL_TIMEPOINTS)} 切片寬表；"
          f"錨點有效天數 {valid_anchor}")

    # 資料特性檢查：09:00:00 切片是否為「參考價（前一日收盤）」而非真實開盤價。
    prev_close = tpex_df["close"].shift(1).reindex(opens.index)
    eq00 = int((np.abs(opens["09:00:00"] - prev_close) < 1e-9).sum())
    n00 = int(opens["09:00:00"].notna().sum())
    if n00 and eq00 / n00 > 0.5:
        print(f"[注意] 09:00:00 切片有 {eq00}/{n00} 天等於前一日收盤，"
              "為集合競價尚未揭示的『參考價』，無法產生跳空訊號；")
        print("       真實開盤價自 09:00:05 起才有效。下列統計已排除無交易的退化切片。")

    # --- 步驟 2：region 分布（baseline + 三個錨點，提供直覺對照）---
    anchor_versions = {"日線open(baseline)": tpex_regions_daily}
    for tp in ANCHORS:
        anchor_versions[tp] = tpex_regions_at(tpex_df, opens, tp)
    print_region_distribution(anchor_versions)

    # --- 步驟 3：濾網事件（與 TPEx 時間點無關，只建一次）---
    tx_kdzg = set(tx_regions[tx_regions == "開低走高"].index)
    taiex_kdzg = set(taiex_regions[taiex_regions == "開低走高"].index)
    backbone = tx_kdzg & taiex_kdzg

    ev_filtered = build_filtered_events(
        all_gains, suspension_df, data, backbone,
        MARKET_VALUE_THRESHOLD, TURNOVER_THRESHOLD)
    print(f"\n通過個股濾網（漲幅8~9.5% × 市值≤100億 × 周轉率≥0.5% × 可現股當沖賣）"
          f"且落在 TX∩TAIEX 開低走高日的事件：{len(ev_filtered)} 筆")
    all_trades = build_event_trades(ev_filtered, data)

    # baseline（日線 open）績效，作為水平參考
    base_sub = all_trades[all_trades["event_date"].isin(
        set(tpex_regions_daily[tpex_regions_daily == "開低走高"].index))]
    base_stats = compute_stats(base_sub.sort_values("date"))
    base_sharpe = base_stats["sharpe"]
    print(f"\nbaseline（日線 open）：交易 {base_stats['n_trades']} 筆，"
          f"總損益 {base_stats['total_pnl']:,.0f}，Sharpe {base_sharpe:.4f}")

    # --- 步驟 4：各切片全掃描 ---
    print(f"\n掃描 {len(ALL_TIMEPOINTS)} 個切片（每 {STEP_LABEL}，"
          "09:00:00~09:10:00）...")
    scan = scan_timepoints(tpex_df, opens, all_trades, tpex_regions_daily)
    # 輸出檔名帶粒度後綴（1min / 5sec），方便兩種粒度並存對照
    suffix = "1min" if SCAN_STEP_SECONDS == 60 else f"{SCAN_STEP_SECONDS}sec"
    scan_csv = os.path.join(OUTPUT_DIR, f"tpex_timing_scan_{suffix}.csv")
    scan.to_csv(scan_csv, index=False)
    print(f"[csv] 已存逐切片結果 {scan_csv}")

    # --- 步驟 5：高原區偵測 + 熱力圖 ---
    # 退化切片（無交易，如 09:00:00 參考價）不參與峰值/高原判定，但保留在圖上。
    plateau = detect_plateau(scan, PLATEAU_FRAC)
    plot_timing_heatmap(scan, plateau, base_sharpe,
                        os.path.join(OUTPUT_DIR,
                                     f"tpex_timing_heatmap_{suffix}.png"))

    # 大約每分鐘列一個摘要點，方便快速掃讀整體形狀
    summary_every = max(1, round(60 / SCAN_STEP_SECONDS))
    print(f"\n各切片摘要（每 {STEP_LABEL}；Sharpe / 總損益 / 交易筆數）：")
    print(f"{'時間':<10}| {'交易筆數':>6} | {'總損益':>11} | {'勝率':>7} | {'Sharpe':>8}")
    print("-" * 54)
    for i in range(0, len(scan), summary_every):
        r = scan.iloc[i]
        wr = f"{r['win_rate']:.2%}" if r["n_trades"] else "-"
        print(f"{r['time']:<10}| {int(r['n_trades']):>6} | "
              f"{r['total_pnl']:>11,.0f} | {wr:>7} | {r['sharpe']:>8.4f}")

    # --- 摘要統計 + 結論 ---
    print("\n" + "=" * 72)
    print("摘要統計：時間粒度掃描")
    print("=" * 72)
    vs = scan.loc[scan["n_trades"] > 0, "sharpe"]
    print(f"  Sharpe 全域（{len(vs)} 個有效切片，已排除退化切片）："
          f"min={vs.min():.3f}, max={vs.max():.3f}, "
          f"mean={vs.mean():.3f}, std={vs.std():.3f}")
    print(f"  最佳單點：{plateau['peak_time']}（Sharpe {plateau['peak_sharpe']:.4f}）")

    if plateau["start_time"] is not None:
        print(f"\n  高原區（Sharpe >= 峰值×{PLATEAU_FRAC:.0%} = "
              f"{plateau['thr']:.3f} 的最長連續區段）：")
        print(f"    區間：{plateau['start_time']} ~ {plateau['end_time']}"
              f"（{plateau['n_slices']} 個切片，橫跨 {plateau['duration_sec']} 秒）")
        print(f"    區間平均 Sharpe：{plateau['avg_sharpe']:.4f}")
    else:
        print("\n  高原區：無（峰值 Sharpe <= 0 或無連續區段）。")

    print("\n結論：")
    if plateau["is_stable"]:
        print(f"  存在連續穩定的高 Sharpe 高原區（{plateau['start_time']}~"
              f"{plateau['end_time']}，橫跨 {plateau['duration_sec']} 秒、"
              f"平均 Sharpe {plateau['avg_sharpe']:.2f}）。")
        print("  -> 該時間區間具有穩定的訊號區分力，可採用此區間內任一時間點；")
        print(f"     建議取區間中段或末端（較穩定），避免追求單點最優 "
              f"{plateau['peak_time']}。")
    else:
        print("  Sharpe 隨切片上下跳動，找不到橫跨 >= 30 秒的連續穩定高原區，")
        print("  最佳單點屬於孤立突出（noise），不應採用。")
        print("  -> 開盤瞬間的確切時間點不具有穩定的訊號區分力；")
        print("     建議採用較晚、較穩定的時間點（如 09:05 或 09:10）作為保守選擇。")

    print("\n判讀提示：開盤瞬間（09:00 附近）集合競價剛結束、價格易跳動；"
          "若高原區落在較晚時段，代表越晚越穩定。")


if __name__ == "__main__":
    main()
