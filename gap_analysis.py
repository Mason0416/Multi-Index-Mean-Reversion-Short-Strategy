"""隔日開盤 Gap 分析：把最終策略事件依 Gap 分桶，各桶獨立回測。

沿用最終策略的所有觸發條件（cache-only，不重抓資料）：
  - 三指數 AND 開低走高（TX、TAIEX 用日線 open；TPEx 用 09:07:00 的 5 秒盤中價）
  - 強勢股：當日漲幅 8%~9.5%、市值 ≤ 100 億、周轉率 ≥ 0.5%、可現股當沖賣
  - 時間範圍：2015-01-01 ~ 2026-06-01

對每筆事件 (date=T, stock_id) 計算隔日開盤 Gap：
    Gap = (T+1 日 open − T 日 close) / T 日 close
依 Gap 分到 7 個區間（A~G），每個區間跑一次獨立的「隔日開盤放空、收盤回補」
回測（停損 9% 前日收盤基準、單邊滑價 0.15%、手續費六折 + 當沖稅二折、
每筆固定 10 萬元並受開盤量 1% 上限），
比較各 Gap 區間的績效，找出訊號最強的 Gap 帶。

輸出：摘要表、熱力圖（output/gap_heatmap.png）、高原區偵測。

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

# Gap 分桶：(標籤, 範圍說明)，順序即 X 軸順序。
BUCKETS = [
    ("A", "< -2%"),
    ("B", "-2% ~ 0%"),
    ("C", "0% ~ 2%"),
    ("D", "2% ~ 4%"),
    ("E", "4% ~ 6%"),
    ("F", "6% ~ 8%"),
    ("G", "≥ 8%"),
]
BUCKET_LABELS = [b[0] for b in BUCKETS]
# pd.cut 用的邊界（左閉右開 right=False）：對應 A..G。
BUCKET_BINS = [-np.inf, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, np.inf]

MIN_SAMPLE = 10          # 事件數低於此值視為樣本不足
PLATEAU_FRAC = 0.8       # 高原門檻＝峰值 Sharpe 的此比例
PLATEAU_MIN_RUN = 2      # 高原至少需連續幾個相鄰區間

# Gap 濾網：只在 GAP_FILTER_LO <= Gap < GAP_FILTER_HI 才進場（即 C+D 桶）。
GAP_FILTER_LO = 0.0
GAP_FILTER_HI = 0.04


def build_gap_trades(events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """對每筆事件計算隔日開盤 Gap 與「隔日放空」損益。

    對事件 (date=T, stock_id)：
      prev_close = T 日收盤；next_bar = T+1 日 OHLC。
      Gap = (next_bar.open − prev_close) / prev_close。
      pnl = irb._short_trade_pnl(next_bar, prev_close)（與最終策略同一套邏輯）。

    Args:
        events: 事件 (date, stock_id)。
        data: dict[stock_id -> 標準 OHLCV]。

    Returns:
        DataFrame（event_date, date, stock_id, gap, pnl）；
        缺 T 日或 T+1 日資料、價格非正、pnl 為 NaN 者略過。
    """
    records = []
    for _, row in events.iterrows():
        event_date = pd.Timestamp(row["date"])
        stock_id = str(row["stock_id"])
        df = data.get(stock_id)
        if df is None or event_date not in df.index:
            continue

        prev_close = float(df.loc[event_date, "close"])
        pos = df.index.searchsorted(event_date, side="right")
        if pos >= len(df.index):
            continue
        next_day = df.index[pos]
        bar = df.loc[next_day]
        open_ = float(bar["open"])
        if prev_close <= 0 or open_ <= 0:
            continue

        # 沿用最終策略同一 PnL（固定金額下單 + 前日收盤停損）；
        # prev_close 即 T 日收盤，與 gap 分母一致。
        pnl, status = irb._short_trade_pnl(bar, prev_close)  # noqa: SLF001
        if status not in ("ok", "capped"):  # capped 仍成交（部位縮減）
            continue

        records.append({
            "event_date": event_date, "date": next_day, "stock_id": stock_id,
            "gap": (open_ - prev_close) / prev_close, "pnl": pnl,
        })
    return pd.DataFrame(
        records, columns=["event_date", "date", "stock_id", "gap", "pnl"])


def assign_buckets(trades: pd.DataFrame) -> pd.DataFrame:
    """依 gap 欄位把交易分到 A~G 桶（左閉右開）。

    Args:
        trades: build_gap_trades 輸出（需含 gap 欄）。

    Returns:
        原 DataFrame 加一欄 bucket（Categorical，序為 A..G）。
    """
    out = trades.copy()
    out["bucket"] = pd.cut(out["gap"], bins=BUCKET_BINS, labels=BUCKET_LABELS,
                           right=False)
    return out


def bucket_stats(bucket_df: pd.DataFrame, total_trading_days: int) -> dict:
    """計算單一 Gap 桶的績效（Sharpe 為活躍比例調整後版本）。

    Args:
        bucket_df: 該桶的交易（含 event_date, date, gap, pnl）。
        total_trading_days: 全市場交易日數（調整後 Sharpe 的分母基準）。

    Returns:
        dict：n_trades, total_pnl, win_rate, adj_sharpe, max_drawdown, avg_gap。
    """
    if bucket_df.empty:
        return {"n_trades": 0, "total_pnl": 0.0, "win_rate": float("nan"),
                "adj_sharpe": 0.0, "max_drawdown": 0.0, "avg_gap": float("nan")}

    ordered = bucket_df.sort_values("date")
    base = irb.compute_stats(ordered)          # 提供筆數/損益/勝率/回撤
    daily = ordered.groupby("event_date")["pnl"].sum()
    adj = mf.adjusted_sharpe(daily, total_trading_days)
    return {
        "n_trades": base["n_trades"],
        "total_pnl": base["total_pnl"],
        "win_rate": base["win_rate"],
        "adj_sharpe": adj,
        "max_drawdown": base["max_drawdown"],
        "avg_gap": float(bucket_df["gap"].mean()),
    }


def detect_plateau(sharpes: list, valid: list, frac: float = PLATEAU_FRAC,
                   min_run: int = PLATEAU_MIN_RUN) -> dict:
    """在有序 Gap 區間上找 Sharpe 高原區（連續 >= 峰值×frac 的最長區塊）。

    僅計樣本足夠（valid=True）的區間；樣本不足者以 -inf 屏蔽，不能成為高原。

    Args:
        sharpes: 各區間調整後 Sharpe（與 BUCKET_LABELS 對齊）。
        valid: 各區間樣本是否足夠（bool 清單）。
        frac: 高原門檻＝峰值 Sharpe 的此比例。
        min_run: 高原至少需連續幾個相鄰區間。

    Returns:
        dict：start, end, avg_sharpe, thr, peak；無高原時回 None。
    """
    s = np.array([sh if v else -np.inf for sh, v in zip(sharpes, valid)],
                 dtype=float)
    if not np.isfinite(s).any() or np.nanmax(s) <= 0:
        return None

    peak = float(np.max(s[np.isfinite(s)]))
    thr = peak * frac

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
    avg = float(np.mean([sharpes[i] for i in range(best_start, best_end + 1)]))
    return {"start": BUCKET_LABELS[best_start], "end": BUCKET_LABELS[best_end],
            "start_idx": best_start, "end_idx": best_end,
            "avg_sharpe": avg, "thr": thr, "peak": peak}


def print_summary(rows: list) -> None:
    """印出各 Gap 區間的績效摘要表，並對樣本不足者標警告。

    Args:
        rows: list of (label, range_str, stats dict)。
    """
    print("\n" + "=" * 92)
    print("隔日開盤 Gap 分區回測摘要（隔日放空，含停損9%+滑價0.15%；Sharpe=調整後）")
    print("=" * 92)
    print(f"{'區間':<4}| {'範圍':<10}| {'事件筆數':>6} | {'平均Gap':>7} | "
          f"{'總損益':>11} | {'勝率':>7} | {'Sharpe':>8} | {'最大回撤':>11}")
    print("-" * 92)
    for label, rng, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        avg_gap = f"{s['avg_gap']:.2%}" if s["n_trades"] else "-"
        warn = "  ⚠樣本不足" if 0 < s["n_trades"] < MIN_SAMPLE else ""
        print(f"{label:<4}| {rng:<10}| {s['n_trades']:>6} | {avg_gap:>7} | "
              f"{s['total_pnl']:>11,.0f} | {wr:>7} | {s['adj_sharpe']:>8.4f} | "
              f"{s['max_drawdown']:>11,.0f}{warn}")


def plot_gap_heatmap(rows: list, plateau: dict, out_path: str) -> None:
    """畫 Gap 區間的 Sharpe 熱力柱狀圖 + 總損益折線（右軸），標出高原區。

    柱高與柱色皆表 Sharpe（調整後），右軸折線為總損益；樣本不足區間標記文字。

    Args:
        rows: list of (label, range_str, stats dict)（順序 A..G）。
        plateau: detect_plateau 輸出（None 表無高原）。
        out_path: 圖檔輸出路徑。
    """
    labels = [r[0] for r in rows]
    ranges = [r[1] for r in rows]
    sharpes = [r[2]["adj_sharpe"] for r in rows]
    totals = [r[2]["total_pnl"] for r in rows]
    counts = [r[2]["n_trades"] for r in rows]
    x = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(13, 7))
    norm = plt.Normalize(min(sharpes), max(sharpes))
    colors = plt.cm.viridis(norm(sharpes))
    ax1.bar(x, sharpes, color=colors, edgecolor="black", linewidth=0.6,
            zorder=2)
    ax1.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax1.set_ylabel("Sharpe（調整後）")
    ax1.set_xlabel("隔日開盤 Gap 區間")

    # 高原區陰影
    if plateau is not None:
        ax1.axvspan(plateau["start_idx"] - 0.5, plateau["end_idx"] + 0.5,
                    color="orange", alpha=0.15, zorder=1,
                    label=(f"高原區 {plateau['start']}~{plateau['end']}"
                           f"（平均 {plateau['avg_sharpe']:.2f}）"))

    # 樣本不足標記
    for i, (n, sh) in enumerate(zip(counts, sharpes)):
        if 0 <= n < MIN_SAMPLE:
            y = sh + (0.02 if sh >= 0 else -0.06) * max(1, abs(max(sharpes)))
            ax1.text(x[i], y, "樣本不足", ha="center", va="bottom",
                     fontsize=8, color="tab:red", rotation=0, zorder=4)

    # 右軸：總損益折線
    ax2 = ax1.twinx()
    ax2.plot(x, totals, color="tab:red", marker="o", linewidth=1.5,
             zorder=3, label="總損益")
    ax2.set_ylabel("總損益（元）", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{lab}\n{rng}" for lab, rng in zip(labels, ranges)])
    ax1.set_title("隔日開盤 Gap 區間：Sharpe（柱/顏色）與總損益（折線）")

    sm = ScalarMappable(norm=norm, cmap="viridis")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, pad=0.10, fraction=0.045)
    cbar.set_label("Sharpe（調整後）")

    lines_labels = ax1.get_legend_handles_labels()
    if lines_labels[0]:
        ax1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def version_stats(trades: pd.DataFrame, total_trading_days: int) -> dict:
    """計算某版本交易集的完整績效（含觸發天數與調整後 Sharpe）。

    Args:
        trades: 該版本的交易（含 event_date, date, pnl）。
        total_trading_days: 全市場交易日數（調整後 Sharpe 的分母基準）。

    Returns:
        dict：n_trades, n_days, total_pnl, win_rate, adj_sharpe, max_drawdown。
    """
    ordered = trades.sort_values("date")
    base = irb.compute_stats(ordered)
    daily = ordered.groupby("event_date")["pnl"].sum() if not ordered.empty \
        else pd.Series(dtype=float)
    return {
        "n_trades": base["n_trades"],
        "n_days": base["n_days"],
        "total_pnl": base["total_pnl"],
        "win_rate": base["win_rate"],
        "adj_sharpe": mf.adjusted_sharpe(daily, total_trading_days),
        "max_drawdown": base["max_drawdown"],
    }


def print_version_comparison(rows: list) -> None:
    """印出「原版 vs Gap 濾網版本」的績效對比表。

    Args:
        rows: list of (版本標籤, version_stats 輸出 dict)。
    """
    print("\n" + "=" * 96)
    print("Gap 濾網對比：原版 vs 只做 0% <= Gap < 4%（其餘條件與成本完全相同）")
    print("=" * 96)
    print(f"{'版本':<20}| {'交易筆數':>6} | {'觸發天數':>6} | {'總損益':>11} | "
          f"{'勝率':>7} | {'調整後Sharpe':>11} | {'最大回撤':>11}")
    print("-" * 96)
    for label, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        print(f"{label:<20}| {s['n_trades']:>6} | {s['n_days']:>6} | "
              f"{s['total_pnl']:>11,.0f} | {wr:>7} | {s['adj_sharpe']:>11.4f} | "
              f"{s['max_drawdown']:>11,.0f}")


def main() -> None:
    """主流程：重建最終事件 → 算 Gap 分桶 → 各桶回測 → 摘要/熱力圖/高原區。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")

    events = mf.get_final_events(api, data)
    print(f"最終策略觸發事件：{len(events)} 筆")

    trades = assign_buckets(build_gap_trades(events, data))
    print(f"可計算 Gap 的交易：{len(trades)} 筆")

    trading_days = mf.all_trading_days(data)
    total_days = len(trading_days)
    print(f"全市場交易日數（調整後 Sharpe 分母）：{total_days}")

    # 各桶回測
    rows, sharpes, valid = [], [], []
    for label, rng in BUCKETS:
        sub = trades[trades["bucket"] == label]
        s = bucket_stats(sub, total_days)
        rows.append((label, rng, s))
        sharpes.append(s["adj_sharpe"])
        valid.append(s["n_trades"] >= MIN_SAMPLE)

    print_summary(rows)

    # 樣本不足警告
    weak = [f"{lab}（{s['n_trades']} 筆）"
            for lab, _, s in rows if 0 < s["n_trades"] < MIN_SAMPLE]
    if weak:
        print(f"\n[警告] 下列區間事件數 < {MIN_SAMPLE}，Sharpe 不穩定僅供參考："
              f"{'、'.join(weak)}")
    empty = [lab for lab, _, s in rows if s["n_trades"] == 0]
    if empty:
        print(f"[警告] 下列區間無任何事件：{'、'.join(empty)}")

    # 高原區偵測 + 熱力圖
    plateau = detect_plateau(sharpes, valid)
    plot_gap_heatmap(rows, plateau, os.path.join(OUTPUT_DIR, "gap_heatmap.png"))

    print("\n" + "=" * 60)
    print("高原區偵測（Sharpe 調整後）")
    print("=" * 60)
    if plateau is not None:
        print(f"高原區：{plateau['start']}~{plateau['end']}，"
              f"平均Sharpe {plateau['avg_sharpe']:.4f}")
        print(f"（判定門檻：Sharpe >= 峰值 {plateau['peak']:.4f} × "
              f"{PLATEAU_FRAC:.0%} = {plateau['thr']:.4f}，"
              f"至少連續 {PLATEAU_MIN_RUN} 個相鄰區間；樣本不足區間不列入）")
    else:
        # 找樣本足夠區間中的最高單點供參考
        cand = [(s["adj_sharpe"], lab)
                for lab, _, s in rows if s["n_trades"] >= MIN_SAMPLE]
        best = max(cand) if cand else None
        tip = f"（最高單點：{best[1]}，Sharpe {best[0]:.4f}）" if best else ""
        print(f"無穩定高原，建議以最高單點為參考 {tip}")

    # ===== Gap 濾網版本：只做 0% <= Gap < 4%（C+D 桶）=====
    orig_stats = version_stats(trades, total_days)
    gap_mask = (trades["gap"] >= GAP_FILTER_LO) & (trades["gap"] < GAP_FILTER_HI)
    gap_trades = trades[gap_mask].copy()
    gap_stats = version_stats(gap_trades, total_days)

    print_version_comparison([
        ("原版（無Gap濾網）", orig_stats),
        ("Gap 0%~4% 版本", gap_stats),
    ])

    print("\n【Gap 0%~4% 版本】逐年拆解")
    mf.print_yearly(gap_trades, trading_days)


if __name__ == "__main__":
    main()
