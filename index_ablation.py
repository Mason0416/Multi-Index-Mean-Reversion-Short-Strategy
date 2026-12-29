"""指數條件消融：固定濾網下，測試 8 種指數訊號組合。

固定條件（已確定的濾網，取自 main_final）：
  - 強勢股 5%~9.5%、市值 ≤200億、周轉率 ≥1%、可現股當沖賣
  - Gap：-3%~不限（gap_lo=-3%、不設上限）
  - 停損 前日收盤 × 1.09、倉位 min(100萬, 當日開盤成交額 × 10%)、
    單邊滑價 0.15%、手續費六折 + 當沖稅二折

測試 8 種指數組合（開低走高；TPEx 用 09:07:00 盤中價）：
  不用指數 / 只用 TX / 只用 TAIEX / 只用 TPEx /
  TX AND TAIEX / TX AND TPEx / TAIEX AND TPEx / TX AND TAIEX AND TPEx。

做法：以「不用指數」的全體強勢股事件建一次交易，附上每筆事件當日
TX/TAIEX/TPEx 是否開低走高的旗標，各組合只是對交易做布林篩選。

輸出：摘要表 + output/index_ablation.png（雙 Y 軸：左 Calmar、右 交易筆數）。

執行：python index_ablation.py（cache-only；首次跑全體強勢股市值可能需補抓快取）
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

from plot_labels import en  # noqa: E402  (chart labels only)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"
GAP_LO = -0.03                    # Gap 下限 -3%
GAP_HI = float("inf")            # Gap 不設上限

# (組合標籤, 需要開低走高的指數清單)
COMBOS = [
    ("不用指數", []),
    ("只用 TX", ["TX"]),
    ("只用 TAIEX", ["TAIEX"]),
    ("只用 TPEx", ["TPEx"]),
    ("TX AND TAIEX", ["TX", "TAIEX"]),
    ("TX AND TPEx", ["TX", "TPEx"]),
    ("TAIEX AND TPEx", ["TAIEX", "TPEx"]),
    ("TX AND TAIEX AND TPEx", ["TX", "TAIEX", "TPEx"]),
]
FLAG_COL = {"TX": "tx_ok", "TAIEX": "taiex_ok", "TPEx": "tpex_ok"}


def index_kdzg_sets(api) -> dict:
    """回傳 TX / TAIEX / TPEx 各自「開低走高」的日期集合。

    TX、TAIEX 用日線 open 的 region；TPEx 用 09:07:00 盤中價的 region。

    Args:
        api: DataLoader 實例。

    Returns:
        dict[name -> set[pd.Timestamp]]。
    """
    frames = mf.get_index_frames(api)
    tpex_df = frames["TPEx"]
    dates = [d for d in tpex_df.index
             if pd.Timestamp(irb.START_DATE) <= d <= pd.Timestamp(irb.END_DATE)]
    opens = tta.build_timepoint_opens(dates)
    if mf.TPEX_OBSERVE_TIME not in opens.columns:
        raise ValueError(
            f"5 秒快取缺少 {mf.TPEX_OBSERVE_TIME} 切片，無法建立 TPEx region。")

    tx_r = irb.classify_regions(frames["TX"])
    taiex_r = irb.classify_regions(frames["TAIEX"])
    tpex_r = tta.tpex_regions_at(tpex_df, opens, mf.TPEX_OBSERVE_TIME)
    return {
        "TX": set(tx_r[tx_r == "開低走高"].index),
        "TAIEX": set(taiex_r[taiex_r == "開低走高"].index),
        "TPEx": set(tpex_r[tpex_r == "開低走高"].index),
    }


def combo_stats(sub: pd.DataFrame, total_days: int) -> dict:
    """計算一組交易的指標（含 Calmar 與均比損益）。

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


def print_summary(rows: list) -> None:
    """印出 8 種指數組合的摘要表。

    Args:
        rows: list of (組合標籤, stats dict)。
    """
    print("\n" + "=" * 104)
    print("指數條件消融（固定：漲幅5-9.5% × 市值≤200億 × 周轉≥1% × Gap -3%~不限）")
    print("=" * 104)
    print(f"{'組合':<24}| {'交易筆數':>6} | {'觸發天數':>6} | {'總損益':>12} | "
          f"{'最大回撤':>12} | {'Calmar':>7} | {'勝率':>7} | "
          f"{'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 104)
    for label, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        print(f"{label:<24}| {s['n_trades']:>6} | {s['n_days']:>6} | "
              f"{s['total_pnl']:>12,.0f} | {s['max_drawdown']:>12,.0f} | "
              f"{calmar:>7} | {wr:>7} | {s['adj_sharpe']:>11.4f} | "
              f"{s['avg_pnl']:>9,.0f}")


def plot_index_ablation(labels: list, calmars: list, counts: list,
                        out_path: str) -> None:
    """雙 Y 軸圖：左軸 Calmar（柱），右軸 交易筆數（折線）。

    Args:
        labels: 8 種組合標籤。
        calmars / counts: 各組合的 Calmar / 交易筆數。
        out_path: 圖檔輸出路徑。
    """
    x = np.arange(len(labels))
    heights = [c if np.isfinite(c) else 0.0 for c in calmars]

    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax1.bar(x, heights, color="tab:blue", alpha=0.85, zorder=2, label="Calmar")
    ax1.set_ylabel("Calmar (total P&L / |max drawdown|)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=1)
    for i, c in enumerate(calmars):
        ax1.text(i, heights[i], "NaN" if not np.isfinite(c) else f"{c:.2f}",
                 ha="center", va="bottom", fontsize=9, color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(x, counts, color="tab:red", marker="o", linewidth=1.8,
             zorder=3, label="Trades")
    ax2.set_ylabel("Trades", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.set_xticks(x)
    ax1.set_xticklabels([en(l) for l in labels], rotation=25, ha="right")
    ax1.set_title("Index-condition ablation: Calmar (left) vs number of trades (right)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def main() -> None:
    """主流程：建全體強勢股交易、附指數旗標 → 各組合統計 → 表 + 圖。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    # 「不用指數」= 全體強勢股（濾網已套用）；各指數組合為其子集。
    events = mf.get_final_events(api, data, require_index_signal=False)
    trades = irb._build_trades_position(  # noqa: SLF001
        events, data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT, gap_lo=GAP_LO, gap_hi=GAP_HI)
    print(f"全體強勢股事件 {len(events)} 筆、交易 {len(trades)} 筆")

    kdzg = index_kdzg_sets(api)
    for name, col in FLAG_COL.items():
        trades[col] = trades["event_date"].isin(kdzg[name])

    rows, calmars, counts = [], [], []
    for label, members in COMBOS:
        mask = pd.Series(True, index=trades.index)
        for m in members:
            mask &= trades[FLAG_COL[m]]
        s = combo_stats(trades[mask], total_days)
        rows.append((label, s))
        calmars.append(s["calmar"])
        counts.append(s["n_trades"])

    print_summary(rows)
    plot_index_ablation([lab for lab, _ in COMBOS], calmars, counts,
                        os.path.join(OUTPUT_DIR, "index_ablation.png"))


if __name__ == "__main__":
    main()
