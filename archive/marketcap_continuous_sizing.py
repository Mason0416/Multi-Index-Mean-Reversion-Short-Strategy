"""市值連續函數倉位：以 min(2.0, max(0.3, 市值/100億)) 取代三段式係數。

下單倍數 = clip(市值 / 100億, 0.3, 2.0)   （與市值成正比，封頂 2.0、下限 0.3）
理論下單金額 = 100萬 × 下單倍數
實際下單金額 = min(理論下單金額, 當日開盤成交額 × 10%)
實際股數 = 無條件捨去(實際下單金額 / 進場價)；< 1 股略過

先印原始公式（無校準）的平均下單金額；若明顯偏離 v6 的 ~98萬，
外乘單一校準常數拉回 ~97.5萬（報酬中性），保持公式簡單可解釋。

其餘沿用 v6 基礎條件（TX AND TPEx、漲幅5-9.5%、市值≤200億、周轉≥1%、
Gap -3%~不限、停損 前日收盤×1.09、上限=開盤成交額10%、滑價、手續費）。

執行：python marketcap_continuous_sizing.py（cache-only）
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
MV_REF = 100e8              # 100億（下單倍數 = 市值 / 100億）
MULT_LO, MULT_HI = 0.3, 2.0
TARGET_AMOUNT = 975_000    # 報酬中性目標（與 grid 一致，便於對比）


def build_prep(v6_events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """iterate v6 事件一次，記市值與倉位所需價格/流動性上限。"""
    rows = []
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
        rows.append({
            "event_date": event_date, "date": df.index[pos],
            "stock_id": stock_id, "market_value": float(row["market_value"]),
            "open": open_, "high": float(bar["high"]),
            "close": float(bar["close"]), "prev_close": prev_close,
            "liq_cap": irb._bar_volume(bar) * open_ * mf.POSITION_VOL_FRAC,  # noqa: SLF001
        })
    return pd.DataFrame(rows)


def amounts(prep: pd.DataFrame, k: float) -> np.ndarray:
    """連續倍數下的實際下單金額（含流動性上限）；k=外乘校準常數。"""
    mult = np.clip(prep["market_value"].to_numpy() / MV_REF, MULT_LO, MULT_HI)
    return np.minimum(mf.POSITION_BASE * mult * k, prep["liq_cap"].to_numpy())


def calibrate(prep: pd.DataFrame) -> float:
    """二分搜尋校準常數 k，使平均下單金額 ≈ TARGET_AMOUNT。"""
    lo, hi = 0.3, 8.0
    for _ in range(60):
        k = (lo + hi) / 2
        if amounts(prep, k).mean() < TARGET_AMOUNT:
            lo = k
        else:
            hi = k
    return (lo + hi) / 2


def backtest(prep: pd.DataFrame, k: float, total_days: int) -> tuple:
    """vectorized 算 pnl，回傳 (stats, 平均下單金額)。"""
    amount = amounts(prep, k)
    entry = prep["open"].to_numpy() * (1 - irb.SLIPPAGE_PCT)
    shares = np.floor(amount / entry).astype("int64")
    keep = shares >= 1

    p = prep[keep]
    sh = shares[keep].astype(float)
    ent = entry[keep]
    stop_price = p["prev_close"].to_numpy() * (1 + irb.STOP_LOSS_PCT)
    exit_price = np.where(p["high"].to_numpy() >= stop_price, stop_price,
                          p["close"].to_numpy() * (1 + irb.SLIPPAGE_PCT))
    gross = (ent - exit_price) * sh
    cost = ((ent + exit_price) * sh * irb.FEE_RATE
            + ent * sh * irb.EFFECTIVE_TAX_RATE)
    trades = pd.DataFrame({
        "event_date": p["event_date"].to_numpy(), "date": p["date"].to_numpy(),
        "stock_id": p["stock_id"].to_numpy(),
        "pnl": (gross - cost).astype(float),
    })
    stats = combo_stats(trades.sort_values(["date", "stock_id"]), total_days)
    return stats, float(amount[keep].mean())


def main() -> None:
    """主流程：raw 均量 → 校準 → 回測 → 對比表 → 判斷。"""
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
    print(f"v6 交易：{len(v6)} 筆")

    prep = build_prep(v6, data)

    raw_avg = amounts(prep, 1.0).mean()
    print("\n" + "=" * 48)
    print("校準")
    print("=" * 48)
    print(f"  原始公式（無校準 k=1）平均下單金額：{raw_avg:,.0f}")
    print(f"  v6 平均（對照）：980,012")
    if abs(raw_avg - 980012) / 980012 > 0.05:
        k = calibrate(prep)
        print(f"  偏離 > 5% → 外乘單一校準常數 k = {k:.3f}")
    else:
        k = 1.0
        print("  已在 v6 量級 ±5% 內 → 不需校準（k=1）")

    s_cont, avg_amt = backtest(prep, k, total_days)
    print(f"  校準後平均下單金額：{avg_amt:,.0f}")

    print("\n" + "=" * 96)
    print("對比表（報酬中性：平均下單金額 ≈ 97.5萬）")
    print("=" * 96)
    print(f"{'版本':<30}| {'平均下單金額':>10} | {'總損益':>13} | "
          f"{'最大回撤':>13} | {'Calmar':>7} | {'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 96)
    rows = [
        ("v6原版（等權）", 980012, s_v6),
        ("市值分級（grid係數C）", 975000, {
            "total_pnl": 12883412, "max_drawdown": -1638731, "calmar": 7.86,
            "adj_sharpe": 0.7467, "avg_pnl": 3872}),
        (f"連續函數版（市值/100億，封頂{MULT_HI}）", avg_amt, s_cont),
    ]
    for label, amt, s in rows:
        print(f"{label:<30}| {amt:>10,.0f} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {s['calmar']:>7.2f} | "
              f"{s['adj_sharpe']:>11.4f} | {s['avg_pnl']:>9,.0f}")

    print("\n" + "=" * 60)
    print("判斷")
    print("=" * 60)
    print(f"  連續函數版 Calmar {s_cont['calmar']:.2f} "
          f"（v6 {s_v6['calmar']:.2f}、grid係數C 7.86）")
    if s_cont["calmar"] >= s_v6["calmar"]:
        print("  → 優於 v6 等權，且公式單一參數、可解釋"
              "（下單金額與市值成正比、封頂2倍），"
              "在同等績效下優於三段式係數。")
    else:
        print("  → 未優於 v6，連續函數在此不佔優。")


if __name__ == "__main__":
    main()
