"""濾網消融：固定訊號/倉位/成本，逐一移除各濾網看效果。

固定條件（不變）：
  - 訊號：TX AND TPEx 開低走高（TPEx 用 09:07:00 盤中價）
  - 停損 前日收盤 × 1.09、倉位 min(100萬, 當日開盤成交額 × 10%)、
    單邊滑價 0.15%、手續費六折 + 當沖稅二折、可現股當沖賣（不移除）

測試 7 種組合（相對 v6 全濾網逐一拿掉一個；6/7 為更極端）：
  1. 全部濾網(v6)：漲幅5~9.5% + 市值≤200億 + 周轉≥1% + Gap≥-3%
  2. 拿掉漲幅上限：漲幅≥5%（含漲停）+ 市值≤200億 + 周轉≥1% + Gap≥-3%
  3. 拿掉市值：漲幅5~9.5% + 周轉≥1% + Gap≥-3%
  4. 拿掉周轉率：漲幅5~9.5% + 市值≤200億 + Gap≥-3%
  5. 拿掉Gap下限：漲幅5~9.5% + 市值≤200億 + 周轉≥1%（Gap 不限）
  6. 只用漲幅濾網：漲幅5~9.5%（其餘全不限）
  7. 完全不設濾網：只要有 TX∩TPEx 訊號就進場（不限漲幅，全體股票）

做法：組合 1~6 皆為「漲幅≥5% 強勢股（訊號日、可當沖）」的子集——建一次交易、
附 gain/市值/周轉率/gap，再各自布林篩選；組合 7 另建「訊號日全體股票」交易。

輸出：摘要表 + output/filter_ablation.png（雙 Y 軸：左 Calmar、右 交易筆數）。

執行：python filter_ablation.py（首次跑組合 7 全體股票交易量大，需數分鐘）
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
from data_loader import (
    calc_turnover,
    get_day_trading_suspension,
    load_market_value_multiple,
)
from index_ablation import combo_stats, index_kdzg_sets
from market_scanner import filter_day_trading_eligible

from plot_labels import en  # noqa: E402  (chart labels only)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"

GAIN_LO = mf.STRONG_STOCK_MIN            # 5%
GAIN_HI = irb.STRONG_STOCK_MAX          # 9.5%
MV_CAP = mf.MARKET_VALUE_THRESHOLD      # 200 億
TURN_MIN = mf.TURNOVER_THRESHOLD        # 1%
GAP_LO = mf.GAP_LO                       # -3%


def build_strong_trades(api, data: dict) -> pd.DataFrame:
    """建「漲幅≥5% 強勢股（TX∩TPEx 訊號日、可當沖）」交易，附 gain/市值/周轉率/gap。

    不加任何上限/市值/周轉/Gap 濾網（留給各組合篩），供組合 1~6 共用。

    Args:
        api: DataLoader 實例。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl, gain, market_value,
        turnover, gap）。
    """
    all_gains = irb.build_all_gains(data)
    susp = get_day_trading_suspension(irb.START_DATE, irb.END_DATE)
    kdzg = index_kdzg_sets(api)
    sig = kdzg["TX"] & kdzg["TPEx"]

    ev = all_gains[(all_gains["gain"] >= GAIN_LO)
                   & all_gains["date"].isin(sig)]
    ev = filter_day_trading_eligible(ev[["date", "stock_id"]], susp)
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

    trades = irb._build_trades_position(  # noqa: SLF001
        ev[["date", "stock_id"]], data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT, gap_lo=float("-inf"),
        gap_hi=float("inf"))
    meta = ev.rename(columns={"date": "event_date"})
    trades = trades.merge(
        meta[["event_date", "stock_id", "gain", "market_value", "turnover"]],
        on=["event_date", "stock_id"], how="left")

    gaps = []
    for _, row in trades.iterrows():
        df = data[str(row["stock_id"])]
        pc = float(df.loc[row["event_date"], "close"])
        op = float(df.loc[row["date"], "open"])
        gaps.append((op - pc) / pc if pc > 0 else np.nan)
    trades["gap"] = gaps
    return trades


def build_all_trades(api, data: dict) -> pd.DataFrame:
    """建「TX∩TPEx 訊號日全體股票（可當沖）」交易（組合 7：完全不設濾網）。

    Args:
        api: DataLoader 實例。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl）。
    """
    all_gains = irb.build_all_gains(data)
    susp = get_day_trading_suspension(irb.START_DATE, irb.END_DATE)
    kdzg = index_kdzg_sets(api)
    sig = kdzg["TX"] & kdzg["TPEx"]

    ev = all_gains[all_gains["date"].isin(sig)]
    ev = filter_day_trading_eligible(ev[["date", "stock_id"]], susp)
    return irb._build_trades_position(  # noqa: SLF001
        ev[["date", "stock_id"]], data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT, gap_lo=float("-inf"),
        gap_hi=float("inf"))


def print_summary(rows: list) -> None:
    """印出濾網消融摘要表。

    Args:
        rows: list of (組合標籤, stats dict)。
    """
    print("\n" + "=" * 104)
    print("濾網消融（固定：TX AND TPEx 訊號、停損前日收盤×1.09、"
          "倉位 min(100萬,開盤額×10%)、可當沖）")
    print("=" * 104)
    print(f"{'組合':<26}| {'交易筆數':>6} | {'觸發天數':>6} | {'總損益':>13} | "
          f"{'最大回撤':>13} | {'Calmar':>7} | {'勝率':>7} | "
          f"{'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 104)
    for label, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        print(f"{label:<26}| {s['n_trades']:>6} | {s['n_days']:>6} | "
              f"{s['total_pnl']:>13,.0f} | {s['max_drawdown']:>13,.0f} | "
              f"{calmar:>7} | {wr:>7} | {s['adj_sharpe']:>11.4f} | "
              f"{s['avg_pnl']:>9,.0f}")


def plot_filter_ablation(labels: list, calmars: list, counts: list,
                         out_path: str) -> None:
    """雙 Y 軸圖：左軸 Calmar（柱），右軸 交易筆數（折線）。

    Args:
        labels: 組合標籤。
        calmars / counts: 各組合的 Calmar / 交易筆數。
        out_path: 圖檔輸出路徑。
    """
    x = np.arange(len(labels))
    heights = [c if np.isfinite(c) else 0.0 for c in calmars]

    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax1.bar(x, heights, color="tab:blue", alpha=0.85, zorder=2)
    ax1.set_ylabel("Calmar (total P&L / |max drawdown|)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=1)
    for i, c in enumerate(calmars):
        ax1.text(i, heights[i], "NaN" if not np.isfinite(c) else f"{c:.2f}",
                 ha="center", va="bottom" if heights[i] >= 0 else "top",
                 fontsize=9, color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(x, counts, color="tab:red", marker="o", linewidth=1.8, zorder=3)
    ax2.set_ylabel("Trades", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.set_xticks(x)
    ax1.set_xticklabels([en(l) for l in labels], rotation=25, ha="right")
    ax1.set_title("Filter ablation: Calmar (left) vs number of trades (right)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def main() -> None:
    """主流程：建交易 → 7 組合統計 → 表 + 圖 + 最佳判斷。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    ts = build_strong_trades(api, data)      # 組合 1~6 共用
    print(f"強勢股（漲幅≥5%、訊號日）交易：{len(ts)} 筆")
    print("建立組合 7（訊號日全體股票）交易，量大請稍候...")
    ta = build_all_trades(api, data)          # 組合 7
    print(f"全體股票（訊號日）交易：{len(ta)} 筆")

    g = ts["gain"]
    combos = [
        ("1.全部濾網(v6)",
         ts[(g <= GAIN_HI) & (ts["market_value"] <= MV_CAP)
            & (ts["turnover"] >= TURN_MIN) & (ts["gap"] >= GAP_LO)]),
        ("2.拿掉漲幅上限",
         ts[(ts["market_value"] <= MV_CAP) & (ts["turnover"] >= TURN_MIN)
            & (ts["gap"] >= GAP_LO)]),
        ("3.拿掉市值",
         ts[(g <= GAIN_HI) & (ts["turnover"] >= TURN_MIN)
            & (ts["gap"] >= GAP_LO)]),
        ("4.拿掉周轉率",
         ts[(g <= GAIN_HI) & (ts["market_value"] <= MV_CAP)
            & (ts["gap"] >= GAP_LO)]),
        ("5.拿掉Gap下限",
         ts[(g <= GAIN_HI) & (ts["market_value"] <= MV_CAP)
            & (ts["turnover"] >= TURN_MIN)]),
        ("6.只用漲幅濾網", ts[g <= GAIN_HI]),
        ("7.完全不設濾網", ta),
    ]

    rows, calmars, counts = [], [], []
    for label, sub in combos:
        s = combo_stats(sub, total_days)
        rows.append((label, s))
        calmars.append(s["calmar"])
        counts.append(s["n_trades"])

    print_summary(rows)
    plot_filter_ablation([lab for lab, _ in combos], calmars, counts,
                         os.path.join(OUTPUT_DIR, "filter_ablation.png"))

    # 最佳 Calmar + 是否有濾網拿掉反而更好（相對組合 1）
    base_calmar = rows[0][1]["calmar"]
    finite = [(lab, s) for lab, s in rows
              if s["calmar"] == s["calmar"]]
    best = max(finite, key=lambda r: r[1]["calmar"])
    print("\n" + "=" * 60)
    print("結論")
    print("=" * 60)
    print(f"Calmar 最高：{best[0]}（Calmar {best[1]['calmar']:.2f}）")
    better = [(lab, s) for lab, s in rows[1:]
              if s["calmar"] == s["calmar"] and s["calmar"] > base_calmar]
    if better:
        print(f"以下組合 Calmar 高於全濾網 v6（{base_calmar:.2f}）——"
              "拿掉該濾網反而更好：")
        for lab, s in better:
            print(f"  - {lab}：Calmar {s['calmar']:.2f}（v6 {base_calmar:.2f}）")
    else:
        print(f"沒有任何濾網拿掉後 Calmar 高於全濾網 v6（{base_calmar:.2f}）"
              "——現行濾網組合最佳。")


if __name__ == "__main__":
    main()
