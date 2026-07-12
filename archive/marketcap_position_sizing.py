"""市值分級倉位 vs v6 固定金額倉位（v6 基礎條件）。

在 v6 的流動性上限之外，額外用市值分級調整下單金額（篩選範圍 ≤200億 不變）：
  - 小型 市值 < 50億       → 倉位係數 0.5
  - 中型 市值 50億~100億   → 倉位係數 0.75
  - 大型 市值 100億~200億  → 倉位係數 1.0
  理論下單金額 = 基準金額(100萬) × 倉位係數
  實際下單金額 = min(理論下單金額, 當日開盤成交額 × 10%)
  實際股數 = 無條件捨去(實際下單金額 / 進場價)；< 1 股略過

其餘沿用 v6：訊號 TX AND TPEx（TPEx 09:07）、漲幅5-9.5%、市值≤200億、周轉≥1%、
Gap -3%~不限、停損 前日收盤×1.09、滑價0.15%、手續費六折+當沖稅、可現股當沖賣。

輸出：市值分布、v6 vs 市值分級版對比表、逐市值組（等權下）績效分析。

執行：python marketcap_position_sizing.py（cache-only）
"""

import os

import pandas as pd
from dotenv import load_dotenv

import full_grid_search as fg
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

OUTPUT_DIR = "output"

# 市值分級：(上限, 係數, 標籤)；由小到大，最後一組為 200億 上限
TIERS = [
    (50e8, 0.5, "小型(<50億)"),
    (100e8, 0.75, "中型(50-100億)"),
    (200e8, 1.0, "大型(100-200億)"),
]


def _tier(mv: float) -> tuple:
    """回傳市值對應的 (係數, 標籤)。"""
    for cap, coef, label in TIERS:
        if mv < cap:
            return coef, label
    return TIERS[-1][1], TIERS[-1][2]


def build_marketcap_trades(v6_events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """對 v6 事件以「市值分級 × 基準金額」建交易（含 tier 欄）。

    Args:
        v6_events: v6 交易/事件（需含 event_date, stock_id, market_value）。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl, tier）。
    """
    records = []
    for _, row in v6_events.iterrows():
        event_date = pd.Timestamp(row["event_date"])
        stock_id = str(row["stock_id"])
        df = data[stock_id]
        pos = df.index.searchsorted(event_date, side="right")
        if pos >= len(df.index):
            continue
        prev_close = irb._prev_close(df, pos)  # noqa: SLF001
        bar = df.loc[df.index[pos]]
        open_ = float(bar["open"])
        high = float(bar["high"])
        close = float(bar["close"])

        coef, label = _tier(float(row["market_value"]))
        amount = min(mf.POSITION_BASE * coef,
                     irb._bar_volume(bar) * open_ * mf.POSITION_VOL_FRAC)  # noqa: SLF001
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
                        "stock_id": stock_id, "pnl": float(gross - cost),
                        "tier": label})
    return pd.DataFrame(records,
                        columns=["event_date", "date", "stock_id", "pnl",
                                 "tier"])


def print_comparison(rows: list) -> None:
    """印出倉位方式對比表。"""
    print("\n" + "=" * 100)
    print("市值分級倉位對比（v6 基礎條件：TX AND TPEx、漲幅5-9.5%、市值≤200億、"
          "周轉≥1%、Gap -3%~不限）")
    print("=" * 100)
    print(f"{'版本':<28}| {'交易筆數':>6} | {'總損益':>13} | {'最大回撤':>13} | "
          f"{'Calmar':>7} | {'勝率':>7} | {'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 100)
    for label, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        print(f"{label:<28}| {s['n_trades']:>6} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {calmar:>7} | {wr:>7} | "
              f"{s['adj_sharpe']:>11.4f} | {s['avg_pnl']:>9,.0f}")


def print_tier_analysis(v6: pd.DataFrame, total_days: int) -> None:
    """逐市值組績效（在等權=v6 固定金額下），看大市值是否真的更好。

    Args:
        v6: v6 交易（含 pnl、market_value）。
        total_days: 全市場交易日數。
    """
    v6 = v6.copy()
    v6["tier"] = v6["market_value"].apply(lambda m: _tier(float(m))[1])
    print("\n" + "=" * 92)
    print("逐市值組分析（在 v6 等權下，隔離「市值組品質」）")
    print("=" * 92)
    print(f"{'市值組':<16}| {'交易筆數':>6} | {'總損益':>13} | {'最大回撤':>13} | "
          f"{'Calmar':>7} | {'勝率':>7} | {'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 92)
    for _, _, label in TIERS:
        sub = v6[v6["tier"] == label]
        s = combo_stats(sub.sort_values(["date", "stock_id"]), total_days)
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        print(f"{label:<16}| {s['n_trades']:>6} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {calmar:>7} | {wr:>7} | "
              f"{s['adj_sharpe']:>11.4f} | {s['avg_pnl']:>9,.0f}")


def main() -> None:
    """主流程：v6 事件 → 市值分布 → 分級版回測 → 對比 + 逐組分析。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    base = fg.build_base(api, data)
    v6 = base[base["tx_ok"] & base["tpex_ok"]
              & (base["market_value"] <= 200e8) & (base["turnover"] >= 0.01)
              & (base["gap"] >= mf.GAP_LO)].copy()
    print(f"v6 交易：{len(v6)} 筆")

    # 1) 市值分布
    print("\n" + "=" * 48)
    print(f"1) v6 {len(v6)} 筆的市值分布")
    print("=" * 48)
    for _, _, label in TIERS:
        n = int((v6["market_value"].apply(lambda m: _tier(float(m))[1])
                 == label).sum())
        print(f"  {label:<16}：{n} 筆（{n / len(v6):.1%}）")

    # 2) 對比表
    s_v6 = combo_stats(v6.sort_values(["date", "stock_id"]), total_days)
    mc = build_marketcap_trades(v6, data)
    s_mc = combo_stats(mc.sort_values(["date", "stock_id"]), total_days)
    print_comparison([
        ("v6原版（固定100萬）", s_v6),
        ("市值分級版（大市值大部位）", s_mc),
    ])

    # 3) 逐市值組分析（等權下）
    print_tier_analysis(v6, total_days)


if __name__ == "__main__":
    main()
