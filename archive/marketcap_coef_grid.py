"""市值分級係數小範圍 grid：各係數形狀校準到報酬中性（平均下單≈97.5萬）後比較。

在 v6 基礎條件（TX AND TPEx、漲幅5-9.5%、市值≤200億、周轉≥1%、Gap -3%~不限、
停損 前日收盤×1.09、上限=開盤成交額10%、滑價、手續費）上，測試幾組
「小/中/大」市值倉位係數形狀。每組先以全域縮放校準，使整體平均下單金額
落在 95~100萬（目標 97.5萬），確保與 v6 同資金量級（報酬中性）。

執行：python marketcap_coef_grid.py（cache-only）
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
TIER_CAPS = [50e8, 100e8, 200e8]        # 小 <50億 / 中 50-100億 / 大 100-200億
TARGET_AMOUNT = 975_000                 # 校準目標（95~100萬中點）

# 待測係數形狀（小/中/大）
SHAPES = [
    ("B（0.75/1.1/1.5）", [0.75, 1.1, 1.5]),
    ("C（0.6/1.1/1.7，更陡）", [0.6, 1.1, 1.7]),
    ("D（0.5/1.0/1.75，更陡）", [0.5, 1.0, 1.75]),
    ("E（0.85/1.1/1.35，平緩）", [0.85, 1.1, 1.35]),
    ("F（0.9/1.0/1.2，近等權）", [0.9, 1.0, 1.2]),
]


def _tier_idx(mv: float) -> int:
    for i, cap in enumerate(TIER_CAPS):
        if mv < cap:
            return i
    return len(TIER_CAPS) - 1


def build_prep(v6_events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """iterate v6 事件一次，記每筆倉位所需原始量（tier/價格/流動性上限）。"""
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
            "stock_id": stock_id, "tier_idx": _tier_idx(float(row["market_value"])),
            "open": open_, "high": float(bar["high"]),
            "close": float(bar["close"]), "prev_close": prev_close,
            "liq_cap": irb._bar_volume(bar) * open_ * mf.POSITION_VOL_FRAC,  # noqa: SLF001
        })
    return pd.DataFrame(rows)


def _amount(prep: pd.DataFrame, shape: list, s: float) -> np.ndarray:
    """給定形狀與縮放 s，回傳每筆實際下單金額（含流動性上限）。"""
    coef = np.asarray(shape)[prep["tier_idx"].to_numpy()] * s
    return np.minimum(mf.POSITION_BASE * coef, prep["liq_cap"].to_numpy())


def calibrate(prep: pd.DataFrame, shape: list) -> float:
    """二分搜尋縮放 s，使平均下單金額 ≈ TARGET_AMOUNT。"""
    lo, hi = 0.3, 8.0
    for _ in range(60):
        s = (lo + hi) / 2
        if _amount(prep, shape, s).mean() < TARGET_AMOUNT:
            lo = s
        else:
            hi = s
    return (lo + hi) / 2


def backtest(prep: pd.DataFrame, shape: list, s: float,
             total_days: int) -> tuple:
    """以校準後係數 vectorized 算 pnl，回傳 (stats, 平均下單金額, 縮放後係數)。"""
    amount = _amount(prep, shape, s)
    entry = prep["open"].to_numpy() * (1 - irb.SLIPPAGE_PCT)
    shares = np.floor(amount / entry).astype("int64")
    keep = shares >= 1

    p = prep[keep]
    sh = shares[keep].astype(float)
    ent = entry[keep]
    high = p["high"].to_numpy()
    close = p["close"].to_numpy()
    pc = p["prev_close"].to_numpy()
    stop_price = pc * (1 + irb.STOP_LOSS_PCT)
    exit_price = np.where(high >= stop_price, stop_price,
                          close * (1 + irb.SLIPPAGE_PCT))
    gross = (ent - exit_price) * sh
    cost = ((ent + exit_price) * sh * irb.FEE_RATE
            + ent * sh * irb.EFFECTIVE_TAX_RATE)
    trades = pd.DataFrame({
        "event_date": p["event_date"].to_numpy(),
        "date": p["date"].to_numpy(),
        "stock_id": p["stock_id"].to_numpy(),
        "pnl": (gross - cost).astype(float),
    })
    stats = combo_stats(trades.sort_values(["date", "stock_id"]), total_days)
    return stats, float(amount[keep].mean()), [round(c * s, 3) for c in shape]


def main() -> None:
    """主流程：建 prep → 各形狀校準+回測 → 對比表 → 最佳 Calmar。"""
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

    rows = [("v6原版（等權固定100萬）", 980012, s_v6)]
    for name, shape in SHAPES:
        s = calibrate(prep, shape)
        stats, avg_amt, scaled = backtest(prep, shape, s, total_days)
        print(f"  {name}：縮放 {s:.3f} → 係數 {scaled}、"
              f"平均下單金額 {avg_amt:,.0f}")
        rows.append((f"版本{name}", avg_amt, stats))

    print("\n" + "=" * 96)
    print("市值分級係數 grid（報酬中性：平均下單金額 ≈ 97.5萬）")
    print("=" * 96)
    print(f"{'版本':<26}| {'平均下單金額':>10} | {'總損益':>13} | "
          f"{'最大回撤':>13} | {'Calmar':>7} | {'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 96)
    for label, avg_amt, s in rows:
        print(f"{label:<26}| {avg_amt:>10,.0f} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {s['calmar']:>7.2f} | "
              f"{s['adj_sharpe']:>11.4f} | {s['avg_pnl']:>9,.0f}")

    best = max(rows[1:], key=lambda r: r[2]["calmar"])
    print("\n" + "=" * 60)
    print("最佳 Calmar")
    print("=" * 60)
    print(f"  {best[0]}：Calmar {best[2]['calmar']:.2f}、"
          f"總損益 {best[2]['total_pnl']:,.0f}、"
          f"回撤 {best[2]['max_drawdown']:,.0f}、Sharpe {best[2]['adj_sharpe']:.4f}"
          f"（v6 為 {s_v6['calmar']:.2f}）")


if __name__ == "__main__":
    main()
