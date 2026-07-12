"""報酬中性版市值分級：把倉位係數整體放大到 v6 資金量級，再看 Calmar。

原始市值分級版（小0.5/中0.75/大1.0）改善了 Calmar，但整體部署資金較少
（平均係數僅約 0.66）——改善可能只是「減碼降槓桿」。本測試把係數整體放大，
使平均下單金額 ≈ v6 的 ~98萬，隔離「聰明的資金分配」與「單純降槓桿」。

測試係數版本（相對市值由小到大）：
  - 原始（減碼版）：0.5 / 0.75 / 1.0
  - 版本A：0.7 / 1.05 / 1.4
  - 版本B：0.75 / 1.1 / 1.5

其餘沿用 v6 基礎條件（TX AND TPEx、漲幅5-9.5%、市值≤200億、周轉≥1%、
Gap -3%~不限、停損 前日收盤×1.09、倉位上限=開盤成交額10%、滑價、手續費）。

執行：python marketcap_neutral_sizing.py（cache-only）
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import full_grid_search as fg
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

OUTPUT_DIR = "output"
TIER_CAPS = [50e8, 100e8, 200e8]                   # 上限（由小到大）
TIER_LABELS = ["小型(<50億)", "中型(50-100億)", "大型(100-200億)"]

COEF_SETS = [
    ("原始（減碼版）", [0.5, 0.75, 1.0]),
    ("版本A", [0.7, 1.05, 1.4]),
    ("版本B", [0.75, 1.1, 1.5]),
]


def _tier_idx(mv: float) -> int:
    """市值 → 分組索引（0 小 /1 中 /2 大）。"""
    for i, cap in enumerate(TIER_CAPS):
        if mv < cap:
            return i
    return len(TIER_CAPS) - 1


def build_tiered(v6_events: pd.DataFrame, data: dict, coefs: list) -> pd.DataFrame:
    """以指定三組係數建市值分級交易（含 tier、amount 欄，供均量檢查）。

    Args:
        v6_events: v6 交易/事件（需含 event_date, stock_id, market_value）。
        data: 個股 OHLCV 字典。
        coefs: [小, 中, 大] 三組倉位係數。

    Returns:
        DataFrame（event_date, date, stock_id, pnl, tier, amount）。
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

        idx = _tier_idx(float(row["market_value"]))
        amount = min(mf.POSITION_BASE * coefs[idx],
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
                        "tier": TIER_LABELS[idx], "amount": float(amount)})
    return pd.DataFrame(records, columns=["event_date", "date", "stock_id",
                                          "pnl", "tier", "amount"])


def main() -> None:
    """主流程：校準 → 各係數版回測（含均量檢查）→ 對比表 → 判斷。"""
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
    s_v6 = combo_stats(v6.sort_values(["date", "stock_id"]), total_days)

    # 各組占比與原始平均係數
    idx = v6["market_value"].apply(lambda m: _tier_idx(float(m)))
    frac = [float((idx == i).mean()) for i in range(3)]
    orig_avg_coef = sum(c * f for c, f in zip([0.5, 0.75, 1.0], frac))
    print("\n" + "=" * 48)
    print("校準")
    print("=" * 48)
    print(f"  各組占比：小 {frac[0]:.1%} / 中 {frac[1]:.1%} / 大 {frac[2]:.1%}")
    print(f"  原始（減碼版）平均係數 = 0.5×{frac[0]:.3f} + 0.75×{frac[1]:.3f}"
          f" + 1.0×{frac[2]:.3f} = {orig_avg_coef:.3f}")
    print(f"  → 需放大約 {1 / orig_avg_coef:.2f}× 才能讓平均係數 ≈ 1.0")
    print(f"  v6 原版平均下單金額（對照）：980,012")

    # 各係數版回測 + 均量檢查
    stats_rows = [("v6原版（固定100萬）", s_v6)]
    for name, coefs in COEF_SETS:
        tr = build_tiered(v6, data, coefs)
        print("\n" + "-" * 60)
        print(f"{name}（係數 小{coefs[0]}/中{coefs[1]}/大{coefs[2]}）"
              f"各組平均下單金額：")
        for lab in TIER_LABELS:
            sub = tr[tr["tier"] == lab]
            print(f"  {lab:<16}：{sub['amount'].mean():,.0f}"
                  f"（{len(sub)} 筆）")
        print(f"  整體平均下單金額：{tr['amount'].mean():,.0f}")
        stats_rows.append((f"市值分級版（{name}）",
                           combo_stats(tr.sort_values(["date", "stock_id"]),
                                       total_days)))

    # 對比表
    print("\n" + "=" * 100)
    print("對比表（v6 基礎條件；報酬中性 = 平均下單金額拉回 ~98萬）")
    print("=" * 100)
    print(f"{'版本':<26}| {'交易筆數':>6} | {'總損益':>13} | {'最大回撤':>13} | "
          f"{'Calmar':>7} | {'勝率':>7} | {'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 100)
    for label, s in stats_rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        print(f"{label:<26}| {s['n_trades']:>6} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {calmar:>7} | {wr:>7} | "
              f"{s['adj_sharpe']:>11.4f} | {s['avg_pnl']:>9,.0f}")

    # 判斷（以最接近 98萬的報酬中性版為準）
    print("\n" + "=" * 60)
    print("判斷")
    print("=" * 60)
    v6_calmar = s_v6["calmar"]
    for name, _ in COEF_SETS[1:]:                  # A / B（報酬中性）
        s = dict(stats_rows)[f"市值分級版（{name}）"]
        verdict = ("仍 > v6 → 市值分級是有效訊號（非僅降槓桿）"
                   if s["calmar"] > v6_calmar
                   else "≈ 或 < v6 → 先前改善主要來自降槓桿，而非更聰明的分配")
        print(f"  {name}：Calmar {s['calmar']:.2f} vs v6 {v6_calmar:.2f} → {verdict}")


if __name__ == "__main__":
    main()
