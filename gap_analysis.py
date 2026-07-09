"""隔日開盤 Gap 區間分析（最新策略參數）。

沿用 main_final 的最終策略事件與倉位（cache-only，不重抓）：
  - 三指數 AND 開低走高（TPEx 09:07:00）
  - 強勢股 5%~9.5%、市值 ≤200億、周轉率 ≥1%、可現股當沖賣
  - 停損 前日收盤 × 1.09、倉位 min(100萬, 當日開盤成交額 × 10%)、
    單邊滑價 0.15%、手續費六折 + 當沖稅二折

把（未加 Gap 濾網的）交易依隔日開盤 Gap 分成 7 個單一桶（A~G），
再測 6 個連續合併範圍，比較各自的 Calmar / Sharpe 等指標，找最佳 Gap 區間。

Gap = (T+1 日 open − T 日 close) / T 日 close。

輸出：單一桶表、連續範圍表、output/gap_range_v2.png（X=單一桶、色=Calmar，
標連續高原區），並印出「單一桶最佳」與「連續範圍最佳」。

執行：python gap_analysis.py
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

import index_region_backtest as irb
import main_final as mf

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang TC", "Heiti TC", "STHeiti", "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"
MIN_SAMPLE = 30                 # 事件數 < 此值標「樣本不足」（不列入最佳/高原）

# 7 個單一桶（左閉右開）：(標籤, 範圍說明)
BUCKETS = [("A", "< -2%"), ("B", "-2% ~ 0%"), ("C", "0% ~ 2%"),
           ("D", "2% ~ 4%"), ("E", "4% ~ 6%"), ("F", "6% ~ 8%"), ("G", "≥ 8%")]
BUCKET_LABELS = [b[0] for b in BUCKETS]
BUCKET_BINS = [-np.inf, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, np.inf]

# 連續合併範圍：(下限, 上限或 None=不限, 標籤)
CONTINUOUS_RANGES = [
    (-0.02, 0.04, "-2%~4%"), (-0.03, 0.04, "-3%~4%"), (-0.02, 0.02, "-2%~2%"),
    (0.0, 0.04, "0%~4%"), (0.0, 0.02, "0%~2%"), (-0.03, None, "-3%~不限"),
]

PLATEAU_FRAC = 0.8              # 高原門檻＝峰值 Calmar 的此比例
PLATEAU_MIN_RUN = 2            # 高原至少需連續幾個相鄰桶


def build_gap_trades(events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """以最新倉位建交易（不加 Gap 濾網），並附每筆隔日開盤 Gap。

    Args:
        events: 事件 (date, stock_id)（mf.get_final_events 輸出）。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl, gap）。
    """
    trades = irb._build_trades_position(  # noqa: SLF001
        events, data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT,
        gap_lo=float("-inf"), gap_hi=float("inf"))
    gaps = []
    for _, row in trades.iterrows():
        df = data[str(row["stock_id"])]
        prev_close = float(df.loc[row["event_date"], "close"])
        open_ = float(df.loc[row["date"], "open"])
        gaps.append((open_ - prev_close) / prev_close
                    if prev_close > 0 else np.nan)
    trades = trades.copy()
    trades["gap"] = gaps
    return trades


def combo_stats(sub: pd.DataFrame, total_days: int) -> dict:
    """計算一組交易的指標（含 Calmar 與均比損益）。

    Args:
        sub: 該桶/範圍的交易（含 event_date, date, pnl）。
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


def print_stats_table(title: str, rows: list) -> None:
    """印出指標表（事件筆數/觸發天數/總損益/最大回撤/Calmar/勝率/Sharpe/均比）。

    Args:
        title: 表頭。
        rows: list of (label, stats dict)。
    """
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(f"{'區間':<12}| {'事件筆數':>6} | {'觸發天數':>6} | {'總損益':>12} | "
          f"{'最大回撤':>12} | {'Calmar':>7} | {'勝率':>7} | "
          f"{'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 100)
    for label, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        warn = "  ⚠樣本不足" if 0 < s["n_trades"] < MIN_SAMPLE else ""
        print(f"{label:<12}| {s['n_trades']:>6} | {s['n_days']:>6} | "
              f"{s['total_pnl']:>12,.0f} | {s['max_drawdown']:>12,.0f} | "
              f"{calmar:>7} | {wr:>7} | {s['adj_sharpe']:>11.4f} | "
              f"{s['avg_pnl']:>9,.0f}{warn}")


def detect_plateau(calmars: list, valid: list, frac: float = PLATEAU_FRAC,
                   min_run: int = PLATEAU_MIN_RUN) -> dict:
    """在有序單一桶上找 Calmar 高原（連續 >= 峰值×frac 的最長區塊）。

    僅計樣本足夠且 Calmar 有效（非 NaN）的桶；其餘以 -inf 屏蔽。

    Args:
        calmars: 各桶 Calmar（與 BUCKET_LABELS 對齊）。
        valid: 各桶是否樣本足夠（bool 清單）。
        frac / min_run: 高原門檻比例、最少連續桶數。

    Returns:
        dict：start, end, start_idx, end_idx, avg_calmar；無高原回 None。
    """
    s = np.array([c if (v and c == c) else -np.inf
                  for c, v in zip(calmars, valid)], dtype=float)
    if not np.isfinite(s).any() or np.nanmax(s[np.isfinite(s)]) <= 0:
        return None
    thr = float(np.max(s[np.isfinite(s)])) * frac

    best_start, best_end, best_len = None, None, 0
    start = None
    for i, v in enumerate(s):
        if v >= thr:
            start = i if start is None else start
            if i - start + 1 > best_len:
                best_start, best_end, best_len = start, i, i - start + 1
        else:
            start = None
    if best_start is None or best_len < min_run:
        return None
    return {"start": BUCKET_LABELS[best_start], "end": BUCKET_LABELS[best_end],
            "start_idx": best_start, "end_idx": best_end,
            "avg_calmar": float(np.mean(
                [calmars[i] for i in range(best_start, best_end + 1)]))}


def plot_gap_calmar(bucket_rows: list, plateau: dict, out_path: str) -> None:
    """畫單一桶 Calmar 柱狀圖（色=Calmar），標高原區。

    Args:
        bucket_rows: list of (label, range_str, stats)（順序 A..G）。
        plateau: detect_plateau 輸出（None 表無高原）。
        out_path: 圖檔輸出路徑。
    """
    labels = [f"{lab}\n{rng}" for lab, rng, _ in bucket_rows]
    calmars = np.array([s["calmar"] for _, _, s in bucket_rows], dtype=float)
    counts = [s["n_trades"] for _, _, s in bucket_rows]
    x = np.arange(len(labels))

    finite = calmars[np.isfinite(calmars)]
    vmin, vmax = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
    norm = plt.Normalize(vmin, vmax)
    heights = np.where(np.isfinite(calmars), calmars, 0.0)
    colors = [plt.cm.viridis(norm(c)) if np.isfinite(c) else "lightgray"
              for c in calmars]

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.bar(x, heights, color=colors, edgecolor="black", linewidth=0.6, zorder=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    if plateau is not None:
        ax.axvspan(plateau["start_idx"] - 0.5, plateau["end_idx"] + 0.5,
                   color="orange", alpha=0.15, zorder=1,
                   label=(f"高原區 {plateau['start']}~{plateau['end']}"
                          f"（平均 Calmar {plateau['avg_calmar']:.2f}）"))
        ax.legend(loc="upper left")
    for i, (c, n) in enumerate(zip(calmars, counts)):
        txt = "NaN" if not np.isfinite(c) else f"{c:.2f}"
        weak = "*" if 0 < n < MIN_SAMPLE else ""
        y = (heights[i] if heights[i] >= 0 else 0)
        ax.text(i, y + 0.02 * max(1, vmax), f"{txt}{weak}\nn={n}",
                ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("隔日開盤 Gap 單一桶")
    ax.set_ylabel("Calmar（總損益/|最大回撤|）")
    ax.set_title("Gap 單一桶 Calmar（色=Calmar；* = 樣本不足 <30筆）")
    sm = ScalarMappable(norm=norm, cmap="viridis")
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Calmar")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def _fmt_best(label: str, s: dict) -> str:
    """把最佳組合格式化為單行。"""
    calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
    return (f"{label} | 筆數 {s['n_trades']} | 總損益 {s['total_pnl']:,.0f} | "
            f"回撤 {s['max_drawdown']:,.0f} | Calmar {calmar} | "
            f"勝率 {s['win_rate']:.2%} | Sharpe {s['adj_sharpe']:.3f} | "
            f"均比 {s['avg_pnl']:,.0f}")


def main() -> None:
    """主流程：建交易 → 分桶/連續範圍統計 → 高原偵測 → 圖 → 最佳。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    events = mf.get_final_events(api, data)          # 最新濾網 + 指數訊號
    trades = build_gap_trades(events, data)          # 不加 Gap 濾網
    print(f"觸發事件 {len(events)} 筆、可計算 Gap 的交易 {len(trades)} 筆")

    # --- 7 個單一桶 ---
    trades["bucket"] = pd.cut(trades["gap"], bins=BUCKET_BINS,
                              labels=BUCKET_LABELS, right=False)
    bucket_rows = []
    for lab, rng in BUCKETS:
        s = combo_stats(trades[trades["bucket"] == lab], total_days)
        bucket_rows.append((lab, rng, s))
    print_stats_table(
        "隔日開盤 Gap 單一桶（三指數AND、漲幅5-9.5%、市值≤200億、周轉≥1%）",
        [(f"{lab}({rng})", s) for lab, rng, s in bucket_rows])

    # --- 6 個連續合併範圍 ---
    range_rows = []
    for lo, hi, lab in CONTINUOUS_RANGES:
        mask = trades["gap"] >= lo
        if hi is not None:
            mask &= trades["gap"] < hi
        range_rows.append((lab, combo_stats(trades[mask], total_days)))
    print_stats_table("連續合併範圍", range_rows)

    # --- 高原偵測（單一桶 Calmar）+ 圖 ---
    calmars = [s["calmar"] for _, _, s in bucket_rows]
    valid = [s["n_trades"] >= MIN_SAMPLE for _, _, s in bucket_rows]
    plateau = detect_plateau(calmars, valid)
    plot_gap_calmar(bucket_rows, plateau,
                    os.path.join(OUTPUT_DIR, "gap_range_v2.png"))

    # --- 高原結論 + 最佳 ---
    print("\n" + "=" * 60)
    print("高原區與最佳組合（Calmar；最佳僅計樣本足夠 >=30 筆）")
    print("=" * 60)
    if plateau is not None:
        print(f"連續高原：{plateau['start']}~{plateau['end']}，"
              f"平均 Calmar {plateau['avg_calmar']:.2f}")
    else:
        print("無連續高原（相鄰桶 Calmar 未同時維持高檔）")

    ok_buckets = [(f"{lab}({rng})", s) for lab, rng, s in bucket_rows
                  if s["n_trades"] >= MIN_SAMPLE and s["calmar"] == s["calmar"]]
    ok_ranges = [(lab, s) for lab, s in range_rows
                 if s["n_trades"] >= MIN_SAMPLE and s["calmar"] == s["calmar"]]
    if ok_buckets:
        best_b = max(ok_buckets, key=lambda r: r[1]["calmar"])
        print(f"\n單一桶最佳：{_fmt_best(*best_b)}")
    if ok_ranges:
        best_r = max(ok_ranges, key=lambda r: r[1]["calmar"])
        print(f"連續範圍最佳：{_fmt_best(*best_r)}")


if __name__ == "__main__":
    main()
