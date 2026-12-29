"""TX-only 高報酬路線：最大回撤時段細部風險分析。

沿用 tx_only_validation 的 TX-only 組合（只用 TX × 市值≤100億 ×
周轉≥0.5% × Gap≥0%、漲幅5-9.5%、前日收盤停損、流動性上限倉位）。

以「每日損益」建資金曲線，找出最大回撤（峰→谷）時段，分析：
  - 回撤起訖、金額、持續天數、是否已回復
  - 該時段交易統計（筆數/勝率/損益）
  - 虧損最集中的日期與個股 → 判斷單一事件 vs 分散

輸出：分析文字 + output/tx_only_drawdown.png（資金曲線標出回撤區間）。

執行：python tx_only_drawdown.py（cache-only）
"""

import os

import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import full_grid_search as fg
import index_region_backtest as irb

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"


def tx_only_trades(api, data: dict) -> pd.DataFrame:
    """建 TX-only 組合交易（沿用 full_grid_search.build_base 後篩選）。"""
    base = fg.build_base(api, data)
    sub = base[base["tx_ok"] & (base["market_value"] <= 100e8)
               & (base["turnover"] >= 0.005) & (base["gap"] >= 0.0)]
    return sub.sort_values(["date", "stock_id"]).reset_index(drop=True)


def plot_drawdown(equity: pd.Series, peak_d, trough_d, recov_d,
                  out_path: str) -> None:
    """畫資金曲線並標出最大回撤區間（峰→谷，及回復點）。"""
    plt.figure(figsize=(13, 6))
    plt.plot(equity.index, equity.values, color="tab:blue", zorder=2)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.axvspan(peak_d, trough_d, color="tab:red", alpha=0.15, zorder=1,
                label=f"Max drawdown period {peak_d.date()} to {trough_d.date()}")
    plt.scatter([peak_d, trough_d], [equity.loc[peak_d], equity.loc[trough_d]],
                color=["tab:green", "tab:red"], zorder=3, s=50)
    if recov_d is not None:
        plt.axvline(recov_d, color="tab:green", linestyle=":", linewidth=1.5,
                    label=f"Recovery date {recov_d.date()}")
    plt.title("TX-only equity curve and maximum drawdown period")
    plt.xlabel("date")
    plt.ylabel("Cumulative P&L (NT$)")
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"[plot] 已存 {out_path}")


def main() -> None:
    """主流程：找最大回撤 → 分析集中度 → 圖。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()
    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")

    trades = tx_only_trades(api, data)
    print(f"TX-only 交易：{len(trades)} 筆")

    # 每日損益資金曲線與最大回撤（峰→谷）
    daily = trades.groupby("date")["pnl"].sum().sort_index()
    equity = daily.cumsum()
    dd = equity - equity.cummax()
    trough_d = dd.idxmin()
    dd_amount = float(dd.min())
    peak_d = equity.loc[:trough_d].idxmax()
    peak_eq = float(equity.loc[peak_d])
    after = equity.loc[trough_d:]
    recovered = after[after >= peak_eq]
    recov_d = recovered.index[0] if len(recovered) else None

    n_days = int((daily.index >= peak_d).sum() and
                 len(daily.loc[peak_d:trough_d]))
    win = trades[(trades["date"] >= peak_d) & (trades["date"] <= trough_d)]
    win_pnl = float(win["pnl"].sum())

    print("\n" + "=" * 60)
    print("最大回撤時段分析（以每日損益資金曲線）")
    print("=" * 60)
    print(f"回撤峰值日：{peak_d.date()}（累積 {peak_eq:,.0f}）")
    print(f"回撤谷底日：{trough_d.date()}（累積 {equity.loc[trough_d]:,.0f}）")
    print(f"最大回撤金額：{dd_amount:,.0f}")
    print(f"回撤期間交易日數：{len(daily.loc[peak_d:trough_d])}；"
          f"曆日跨度：{(trough_d - peak_d).days} 天")
    if recov_d is not None:
        print(f"已回復：{recov_d.date()}（谷底後 "
              f"{len(equity.loc[trough_d:recov_d]) - 1} 個交易日創新高）")
    else:
        print("尚未回復至前高")
    print(f"\n回撤區間交易：{len(win)} 筆，勝率 {(win['pnl'] > 0).mean():.2%}，"
          f"區間總損益 {win_pnl:,.0f}")

    # 集中度：最差交易日、最差個股
    win_daily = win.groupby("date")["pnl"].sum().sort_values()
    print("\n最差 8 個交易日（區間內）：")
    for d, v in win_daily.head(8).items():
        print(f"  {d.date()}：{v:,.0f}")
    top_day_share = (win_daily.iloc[0] / win_pnl * 100) if win_pnl < 0 else 0

    stock = (win.groupby("stock_id")["pnl"]
             .agg(["sum", "count"]).sort_values("sum"))
    print("\n虧損最大 8 檔個股（區間內）：")
    for sid, r in stock.head(8).iterrows():
        print(f"  {sid}：{r['sum']:,.0f}（{int(r['count'])} 筆）")
    loser_stocks = stock[stock["sum"] < 0]
    top5_stock_loss = float(stock["sum"].head(5).sum())

    print("\n集中度判斷：")
    print(f"  最差單一交易日占區間虧損：{top_day_share:.1f}%")
    print(f"  虧損前 5 檔個股合計：{top5_stock_loss:,.0f}"
          f"（占區間淨損益 {top5_stock_loss / win_pnl * 100:.1f}%）"
          if win_pnl < 0 else "")
    print(f"  區間內虧損個股數：{len(loser_stocks)} / 共 {len(stock)} 檔")

    plot_drawdown(equity, peak_d, trough_d, recov_d,
                  os.path.join(OUTPUT_DIR, "tx_only_drawdown.png"))


if __name__ == "__main__":
    main()
