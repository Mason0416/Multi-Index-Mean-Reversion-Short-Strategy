"""濾網參數 grid search：漲幅門檻 × 市值上限 × 周轉率下限。

固定條件（不變）：
  - 指數訊號：三指數 AND 開低走高（TPEx 用 09:07:00 盤中價）
  - 停損：前日收盤 × 1.09
  - 倉位：min(100萬, 當日開盤成交額 × 10%)
  - 滑價 0.15%、手續費六折 + 當沖稅二折、可現股當沖賣
  - 不加 Gap 濾網

Grid（全交叉，取自各清單所有值）：
  - 漲幅門檻（下限）：5% / 6% / 7% / 8% / 9%（上限固定 9.5%）
  - 市值上限：10億 / 20億 / 50億 / 100億 / 200億 / 不限
  - 周轉率下限：0.1% / 0.5% / 1% / 2% / 不限

效率：基礎事件（門檻 5% + 指數訊號 + 可現股當沖賣）與其每筆 gain/市值/周轉率
只算一次，各組合只是對基礎交易做布林篩選後計算指標。

輸出：
  1. output/filter_grid.csv（依 Calmar 由高到低）
  2. 前 10 名
  3. output/filter_grid_heatmap.png（固定漲幅 8%，X=市值上限、Y=周轉率下限，
     三子圖顏色分別為 Calmar / 調整後Sharpe / 均比損益）
  4. 每個漲幅門檻下的最佳組合

執行：python filter_grid.py（cache-only）
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import index_region_backtest as irb
import main_final as mf
import tpex_timing_analysis as tta
from data_loader import (
    calc_turnover,
    get_day_trading_suspension,
    load_market_value_multiple,
)
from market_scanner import filter_day_trading_eligible

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang TC", "Heiti TC", "STHeiti", "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"
BASE_THRESHOLD = 0.05                 # 基礎事件用最低門檻（其餘門檻為其子集）
MIN_SAMPLE = 30                       # 交易筆數 < 此值標「樣本不足」
HEATMAP_THRESHOLD = 0.08              # 熱力圖固定的漲幅門檻

THRESHOLDS = [0.05, 0.06, 0.07, 0.08, 0.09]
MV_CAPS = [(10e8, "10億"), (20e8, "20億"), (50e8, "50億"),
           (100e8, "100億"), (200e8, "200億"), (None, "不限")]
TURN_MINS = [(0.001, "0.1%"), (0.005, "0.5%"), (0.01, "1%"),
             (0.02, "2%"), (None, "不限")]


def index_signal_dates(api) -> set:
    """三指數 AND 開低走高（TPEx 09:07:00）的交集日集合。

    與 main_final.get_final_events 的指數訊號邏輯相同（此處獨立取用日集合）。

    Args:
        api: DataLoader 實例。

    Returns:
        set[pd.Timestamp]。
    """
    frames = mf.get_index_frames(api)
    tpex_df = frames["TPEx"]
    dates = [d for d in tpex_df.index
             if pd.Timestamp(irb.START_DATE) <= d <= pd.Timestamp(irb.END_DATE)]
    opens = tta.build_timepoint_opens(dates)
    if mf.TPEX_OBSERVE_TIME not in opens.columns:
        raise ValueError(
            f"5 秒快取缺少 {mf.TPEX_OBSERVE_TIME} 切片，無法建立 TPEx region。")
    kdzg = []
    for name in irb.SIGNAL_COMBO:
        if name == "TPEx":
            r = tta.tpex_regions_at(tpex_df, opens, mf.TPEX_OBSERVE_TIME)
        else:
            r = irb.classify_regions(frames[name])
        kdzg.append(set(r[r == "開低走高"].index))
    return set.intersection(*kdzg)


def build_base_events(api, data: dict) -> pd.DataFrame:
    """建立基礎事件（門檻 5% + 指數訊號 + 可現股當沖賣），附 gain/市值/周轉率。

    Args:
        api: DataLoader 實例。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（date, stock_id, gain, market_value, turnover）。
    """
    all_gains = irb.build_all_gains(data)
    susp = get_day_trading_suspension(irb.START_DATE, irb.END_DATE)
    ev = irb.strong_events(all_gains, BASE_THRESHOLD, irb.STRONG_STOCK_MAX)
    ev = filter_day_trading_eligible(ev, susp)
    ev = ev[ev["date"].isin(index_signal_dates(api))].copy()

    ev = ev.merge(all_gains, on=["date", "stock_id"], how="left")

    sids = sorted(ev["stock_id"].unique())
    mv = load_market_value_multiple(sids, irb.START_DATE, irb.END_DATE)
    turn = {sid: calc_turnover(data[sid], mv[sid])
            for sid in sids if sid in mv and sid in data}
    mv_vals, turn_vals = [], []
    for _, row in ev.iterrows():
        sid, d = row["stock_id"], row["date"]
        m = mv.get(sid)
        mv_vals.append(float(m.loc[d, "market_value"])
                       if (m is not None and d in m.index) else np.nan)
        ts = turn.get(sid)
        turn_vals.append(float(ts.loc[d])
                         if (ts is not None and d in ts.index) else np.nan)
    ev["market_value"] = mv_vals
    ev["turnover"] = turn_vals
    return ev[["date", "stock_id", "gain", "market_value", "turnover"]]


def build_base_trades(base_events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """對基礎事件建交易（不加 Gap 濾網），並把 gain/市值/周轉率併回每筆交易。

    Args:
        base_events: build_base_events 輸出。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl, gain, market_value, turnover）。
    """
    trades = irb._build_trades_position(  # noqa: SLF001
        base_events[["date", "stock_id"]], data,
        mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT,
        gap_lo=float("-inf"), gap_hi=float("inf"))
    meta = base_events.rename(columns={"date": "event_date"})
    return trades.merge(
        meta[["event_date", "stock_id", "gain", "market_value", "turnover"]],
        on=["event_date", "stock_id"], how="left")


def combo_stats(sub: pd.DataFrame, total_days: int) -> dict:
    """計算單一組合的績效指標（含 Calmar 與均比損益）。

    Args:
        sub: 該組合的交易（含 event_date, date, pnl）。
        total_days: 全市場交易日數（調整後 Sharpe 分母）。

    Returns:
        dict：n_trades, n_days, total_pnl, max_drawdown, calmar, win_rate,
        adj_sharpe, avg_pnl。最大回撤為 0 時 calmar 為 NaN。
    """
    ordered = sub.sort_values(["date", "stock_id"])
    base = irb.compute_stats(ordered)
    daily = (ordered.groupby("event_date")["pnl"].sum()
             if not ordered.empty else pd.Series(dtype=float))
    dd = base["max_drawdown"]
    n = base["n_trades"]
    return {
        "n_trades": n, "n_days": base["n_days"],
        "total_pnl": base["total_pnl"], "max_drawdown": dd,
        "calmar": (base["total_pnl"] / abs(dd)) if dd != 0 else float("nan"),
        "win_rate": base["win_rate"],
        "adj_sharpe": irb.adjusted_sharpe(daily, total_days),
        "avg_pnl": (base["total_pnl"] / n) if n else 0.0,
    }


def run_grid(trades: pd.DataFrame, total_days: int) -> pd.DataFrame:
    """對所有 (門檻 × 市值上限 × 周轉率下限) 組合計算指標。

    Args:
        trades: build_base_trades 輸出。
        total_days: 全市場交易日數。

    Returns:
        DataFrame，一列一組合（輸出用中文欄名），未排序。
    """
    rows = []
    for thr in THRESHOLDS:
        for cap, cap_label in MV_CAPS:
            for tmin, tmin_label in TURN_MINS:
                mask = trades["gain"] >= thr
                if cap is not None:
                    mask &= trades["market_value"] <= cap
                if tmin is not None:
                    mask &= trades["turnover"] >= tmin
                s = combo_stats(trades[mask], total_days)
                rows.append({
                    "漲幅門檻": f"{thr:.0%}", "市值上限": cap_label,
                    "周轉率下限": tmin_label,
                    "交易筆數": s["n_trades"], "觸發天數": s["n_days"],
                    "總損益": round(s["total_pnl"]),
                    "最大回撤": round(s["max_drawdown"]),
                    "Calmar": s["calmar"], "勝率": s["win_rate"],
                    "調整後Sharpe": s["adj_sharpe"],
                    "均比損益": round(s["avg_pnl"]),
                    "樣本不足": s["n_trades"] < MIN_SAMPLE,
                })
    return pd.DataFrame(rows)


def _plot_filter_heatmaps(df: pd.DataFrame, out_path: str) -> None:
    """畫固定漲幅門檻下的三張熱力圖（Calmar / Sharpe / 均比損益）。

    Args:
        df: run_grid 輸出。
        out_path: 圖檔輸出路徑。
    """
    label = f"{HEATMAP_THRESHOLD:.0%}"
    d = df[df["漲幅門檻"] == label]
    lut = {(r["市值上限"], r["周轉率下限"]): r for _, r in d.iterrows()}
    cap_labels = [c for _, c in MV_CAPS]
    turn_labels = [t for _, t in TURN_MINS]

    metrics = [("Calmar", "Calmar"), ("調整後Sharpe", "調整後Sharpe"),
               ("均比損益", "均比損益")]
    fig, axes = plt.subplots(1, 3, figsize=(22, 6), constrained_layout=True)
    for ax, (col, title) in zip(axes, metrics):
        mat = np.array([[lut[(cl, tl)][col] for cl in cap_labels]
                        for tl in turn_labels], dtype=float)
        finite = mat[np.isfinite(mat)]
        vmin, vmax = (finite.min(), finite.max()) if finite.size else (0, 1)
        mid = (vmin + vmax) / 2
        im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(cap_labels)))
        ax.set_xticklabels(cap_labels, rotation=30, ha="right")
        ax.set_yticks(range(len(turn_labels)))
        ax.set_yticklabels(turn_labels)
        ax.set_xlabel("市值上限")
        ax.set_ylabel("周轉率下限")
        ax.set_title(f"漲幅{label} × {title}")
        for i, tl in enumerate(turn_labels):
            for j, cl in enumerate(cap_labels):
                v = mat[i, j]
                weak = "*" if lut[(cl, tl)]["樣本不足"] else ""
                txt = "NaN" if not np.isfinite(v) else f"{v:,.2f}{weak}"
                color = "white" if (np.isfinite(v) and v < mid) else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"濾網 grid 熱力圖（固定漲幅{label}；* = 樣本不足 <{MIN_SAMPLE}筆）")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def _fmt_row(r: pd.Series) -> str:
    """把一列組合結果格式化為單行文字。"""
    calmar = "NaN" if pd.isna(r["Calmar"]) else f"{r['Calmar']:.2f}"
    weak = " ⚠樣本不足" if r["樣本不足"] else ""
    return (f"漲幅{r['漲幅門檻']} × 市值≤{r['市值上限']} × 周轉≥{r['周轉率下限']}"
            f" | 筆數 {r['交易筆數']} | 總損益 {r['總損益']:,} | "
            f"回撤 {r['最大回撤']:,} | Calmar {calmar} | "
            f"勝率 {r['勝率']:.2%} | Sharpe {r['調整後Sharpe']:.3f} | "
            f"均比 {r['均比損益']:,}{weak}")


def main() -> None:
    """主流程：建基礎交易 → 跑 grid → 排序存 CSV、印前10、熱力圖、各門檻最佳。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    base_events = build_base_events(api, data)
    trades = build_base_trades(base_events, data)
    n_combo = len(THRESHOLDS) * len(MV_CAPS) * len(TURN_MINS)
    print(f"基礎事件 {len(base_events)} 筆、基礎交易 {len(trades)} 筆；"
          f"grid 組合數 {n_combo}")

    df = run_grid(trades, total_days)
    df = df.sort_values("Calmar", ascending=False,
                        na_position="last").reset_index(drop=True)

    csv_path = os.path.join(OUTPUT_DIR, "filter_grid.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[csv] 已存 {len(df)} 組結果 {csv_path}")

    print("\n" + "=" * 60)
    print("前 10 名（依 Calmar；* 為樣本不足）")
    print("=" * 60)
    for i, (_, r) in enumerate(df.head(10).iterrows(), start=1):
        print(f"{i:>2}. {_fmt_row(r)}")

    _plot_filter_heatmaps(df, os.path.join(OUTPUT_DIR, "filter_grid_heatmap.png"))

    print("\n" + "=" * 60)
    print("各漲幅門檻的最佳組合（依 Calmar，僅計樣本足夠 >=30 筆）")
    print("=" * 60)
    for thr in THRESHOLDS:
        label = f"{thr:.0%}"
        cand = df[(df["漲幅門檻"] == label) & (~df["樣本不足"])
                  & df["Calmar"].notna()]
        if cand.empty:
            print(f"漲幅{label}：無樣本足夠且 Calmar 有效的組合")
            continue
        best = cand.iloc[0]  # df 已依 Calmar 排序
        print(f"漲幅{label}：{_fmt_row(best)}")


if __name__ == "__main__":
    main()
