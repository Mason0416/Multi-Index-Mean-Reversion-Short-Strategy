"""TX-only 高報酬路線完整驗證（full_grid_search 排名第 9 的組合）。

選定參數：
  - 指數：只用 TX 開低走高
  - 市值 ≤ 100億、周轉率 ≥ 0.5%、Gap 0%~不限（下限 0、無上限）
  - 其餘同 v6：漲幅 5%~9.5%、停損 前日收盤 × 1.09、
    倉位 min(100萬, 開盤成交額 × 10%)、滑價 0.15%、手續費六折 + 當沖稅

與 v6（TX+TPEx / 200億 / 1% / -3%~不限，Calmar 優先）對比。

做法：沿用 full_grid_search.build_base（gain 5-9.5% 強勢股、TX∪TPEx 訊號日、
含 gain/市值/周轉率/gap 與 TX/TPEx 旗標），兩組合皆為其布林子集。

輸出：TX-only 摘要、逐年拆解、對比表，
      output/tx_only_equity_curve.png、output/tx_only_yearly.png。

執行：python tx_only_validation.py（cache-only）
"""

import os

import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import full_grid_search as fg
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang TC", "Heiti TC", "STHeiti", "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"


def stats_full(sub: pd.DataFrame, total_days: int) -> dict:
    """combo_stats 再補「逐年為正」比例。"""
    s = combo_stats(sub, total_days)
    if sub.empty:
        s["pos_years"] = "0/0"
    else:
        yr = sub.assign(year=pd.to_datetime(sub["event_date"]).dt.year
                        ).groupby("year")["pnl"].sum()
        s["pos_years"] = f"{int((yr > 0).sum())}/{len(yr)}"
    return s


def _calmar_str(s: dict) -> str:
    return "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"


def print_summary(s: dict) -> None:
    """印出 TX-only 完整摘要（含 Calmar）。"""
    print("\n" + "=" * 56)
    print("TX-only 高報酬路線摘要（只用 TX × 市值≤100億 × 周轉≥0.5% × Gap≥0%）")
    print("=" * 56)
    print(f"交易筆數：{s['n_trades']}")
    print(f"觸發天數：{s['n_days']}")
    print(f"總損益：{s['total_pnl']:,.0f}")
    print(f"勝率：{s['win_rate']:.2%}")
    print(f"Calmar（總損益/|最大回撤|）：{_calmar_str(s)}")
    print(f"調整後Sharpe：{s['adj_sharpe']:.4f}")
    print(f"最大回撤：{s['max_drawdown']:,.0f}")
    print(f"逐年為正：{s['pos_years']}")


def print_comparison(s_v6: dict, s_tx: dict) -> None:
    """印出 v6 vs TX-only 對比表。"""
    print("\n" + "=" * 64)
    print("對比：v6（Calmar 優先）vs TX-only（報酬優先）")
    print("=" * 64)
    print(f"{'指標':<16}| {'v6（TX+TPEx）':>16} | {'TX-only':>16}")
    print("-" * 64)
    rows = [
        ("交易筆數", f"{s_v6['n_trades']}", f"{s_tx['n_trades']}"),
        ("觸發天數", f"{s_v6['n_days']}", f"{s_tx['n_days']}"),
        ("總損益", f"{s_v6['total_pnl']:,.0f}", f"{s_tx['total_pnl']:,.0f}"),
        ("勝率", f"{s_v6['win_rate']:.2%}", f"{s_tx['win_rate']:.2%}"),
        ("Calmar", _calmar_str(s_v6), _calmar_str(s_tx)),
        ("調整後Sharpe", f"{s_v6['adj_sharpe']:.4f}", f"{s_tx['adj_sharpe']:.4f}"),
        ("最大回撤", f"{s_v6['max_drawdown']:,.0f}",
         f"{s_tx['max_drawdown']:,.0f}"),
        ("逐年為正", s_v6["pos_years"], s_tx["pos_years"]),
    ]
    for name, a, b in rows:
        print(f"{name:<16}| {a:>16} | {b:>16}")


def plot_equity(trades: pd.DataFrame, title: str, out_path: str) -> None:
    """畫資金曲線。"""
    equity = trades.set_index("date")["pnl"].cumsum()
    plt.figure(figsize=(12, 6))
    plt.plot(equity.index, equity.values, color="tab:blue")
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("date")
    plt.ylabel("累積損益（元）")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"[plot] 已存 {out_path}")


def plot_yearly(yearly: pd.DataFrame, title: str, out_path: str) -> None:
    """畫逐年總損益長條圖（正綠負紅）。"""
    colors = ["tab:green" if v >= 0 else "tab:red" for v in yearly["total"]]
    plt.figure(figsize=(12, 6))
    plt.bar(yearly["year"], yearly["total"], color=colors)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("年份")
    plt.ylabel("總損益（元）")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"[plot] 已存 {out_path}")


def main() -> None:
    """主流程：建 base → 篩 TX-only 與 v6 → 摘要/逐年/圖/對比。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    base = fg.build_base(api, data)

    def order(sub):
        return sub.sort_values(["date", "stock_id"]).reset_index(drop=True)

    tx = order(base[base["tx_ok"] & (base["market_value"] <= 100e8)
                    & (base["turnover"] >= 0.005) & (base["gap"] >= 0.0)])
    v6 = order(base[base["tx_ok"] & base["tpex_ok"]
                    & (base["market_value"] <= 200e8)
                    & (base["turnover"] >= 0.01) & (base["gap"] >= -0.03)])

    s_tx = stats_full(tx, total_days)
    s_v6 = stats_full(v6, total_days)

    print_summary(s_tx)

    print("\n【TX-only】逐年拆解")
    yearly = mf.print_yearly(tx, mf.all_trading_days(data))
    plot_equity(tx, "TX-only（只用TX × 市值≤100億 × 周轉≥0.5% × Gap≥0%）資金曲線",
                os.path.join(OUTPUT_DIR, "tx_only_equity_curve.png"))
    plot_yearly(yearly, "TX-only 逐年總損益",
                os.path.join(OUTPUT_DIR, "tx_only_yearly.png"))

    print_comparison(s_v6, s_tx)


if __name__ == "__main__":
    main()
