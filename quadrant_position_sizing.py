"""市值 × 流動性四象限倉位測試（報酬中性；含轉倉價差修正）。

每個觸發日「當天」動態劃分象限：
  - 依當日所有符合條件強勢股的市值中位數 → 高市值 / 低市值
  - 依當日周轉率中位數 → 高流動性 / 低流動性
  （高 = 該股值 >= 當日中位數；低 = < 當日中位數。單一標的日該股同時 >= 兩中位數，
    歸「高市值高流動」，屬設計必然，故末尾印出象限分布供檢視樣本量。）

四版係數矩陣（HH=高市值高流動、HL=高市值低流動、LH=低市值高流動、LL=低市值低流動）：
  A：HH2.0 HL1.0 LH1.0 LL0.5      B：HH0.5 HL1.0 LH1.0 LL2.0
  C：HH2.0 HL0.5 LH1.0 LL1.0      D：HH1.0 HL2.0 LH0.5 LL1.0

倉位：理論下單金額 = 基準金額 × 象限係數；基準金額經二分校準，使各版**平均下單
金額對齊現行 v6 等權版本**（報酬中性）；實際下單金額 = min(理論, 開盤成交額×10%)。

基礎條件（含轉倉價差修正，與現行 main_final 一致）：TX AND TPEx 開低走高
（TPEx 09:07:00、TX 即時轉倉修正）、漲幅5-9.5%、市值≤200億、周轉≥1%、
Gap -3%~不限、停損 前日收盤×1.09、可現股當沖賣、滑價 0.15%、手續費六折+當沖稅二折。

執行：python quadrant_position_sizing.py（cache-only；TX 期貨原始資料已快取）
"""

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import full_grid_search as fg
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

QUAD_LABEL = {"HH": "高市值高流動", "HL": "高市值低流動",
              "LH": "低市值高流動", "LL": "低市值低流動"}
VERSIONS = {
    "A": {"HH": 2.0, "HL": 1.0, "LH": 1.0, "LL": 0.5},
    "B": {"HH": 0.5, "HL": 1.0, "LH": 1.0, "LL": 2.0},
    "C": {"HH": 2.0, "HL": 0.5, "LH": 1.0, "LL": 1.0},
    "D": {"HH": 1.0, "HL": 2.0, "LH": 0.5, "LL": 1.0},
}


def build_prep(v6: pd.DataFrame, data: dict) -> pd.DataFrame:
    """走訪 v6 事件一次，記市值/周轉率與倉位/出場所需價格與流動性上限。"""
    rows = []
    for _, row in v6.iterrows():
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
            "event_date": event_date, "date": df.index[pos], "stock_id": stock_id,
            "market_value": float(row["market_value"]),
            "turnover": float(row["turnover"]),
            "open": open_, "high": float(bar["high"]), "close": float(bar["close"]),
            "prev_close": prev_close,
            "liq_cap": irb._bar_volume(bar) * open_ * mf.POSITION_VOL_FRAC,  # noqa: SLF001
        })
    return pd.DataFrame(rows)


def assign_quadrants(prep: pd.DataFrame) -> pd.DataFrame:
    """每個 event_date 內以市值/周轉率中位數劃分四象限（新增 quad 欄）。"""
    prep = prep.copy()
    prep["mv_med"] = prep.groupby("event_date")["market_value"].transform("median")
    prep["turn_med"] = prep.groupby("event_date")["turnover"].transform("median")
    hi_mv = prep["market_value"] >= prep["mv_med"]
    hi_liq = prep["turnover"] >= prep["turn_med"]
    quad = np.where(hi_mv & hi_liq, "HH",
                    np.where(hi_mv & ~hi_liq, "HL",
                             np.where(~hi_mv & hi_liq, "LH", "LL")))
    prep["quad"] = quad
    return prep


def _amounts(prep: pd.DataFrame, coef: np.ndarray, base: float) -> np.ndarray:
    """實際下單金額 = min(基準金額 × 象限係數, 開盤成交額×10%)。"""
    return np.minimum(base * coef, prep["liq_cap"].to_numpy())


def _calibrate(prep: pd.DataFrame, coef: np.ndarray, target: float) -> float:
    """二分搜尋基準金額，使平均下單金額 ≈ target（報酬中性）。"""
    lo, hi = 1e4, 5e8
    for _ in range(80):
        base = (lo + hi) / 2
        if _amounts(prep, coef, base).mean() < target:
            lo = base
        else:
            hi = base
    return (lo + hi) / 2


def _backtest(prep: pd.DataFrame, amount: np.ndarray, total_days: int) -> tuple:
    """向量化算 pnl，回傳 (stats, 實際成交平均下單金額)。"""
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
        "stock_id": p["stock_id"].to_numpy(), "pnl": (gross - cost).astype(float),
    })
    stats = combo_stats(trades.sort_values(["date", "stock_id"]), total_days)
    return stats, float(amount[keep].mean())


def main() -> None:
    """主流程：建 base/prep → 象限 → v6 校準基準 → 四版回測 → 對比表。"""
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    base = fg.build_base(api, data)
    v6 = base[base["tx_ok"] & base["tpex_ok"]
              & (base["market_value"] <= 200e8) & (base["turnover"] >= 0.01)
              & (base["gap"] >= mf.GAP_LO)].copy()
    print(f"v6 基礎事件（含轉倉修正）：{len(v6)} 筆")

    prep = assign_quadrants(build_prep(v6, data))

    # 象限分布 -----------------------------------------------------------
    print("\n" + "=" * 52)
    print("四象限事件筆數分布")
    print("=" * 52)
    counts = prep["quad"].value_counts()
    for q in ("HH", "HL", "LH", "LL"):
        n = int(counts.get(q, 0))
        print(f"  {QUAD_LABEL[q]}（{q}）：{n:>5,} 筆（{n / len(prep):>5.1%}）")
    print(f"  合計：{len(prep):,} 筆")

    # v6 等權基準（校準目標 = v6 平均下單金額）----------------------------
    v6_amount = np.minimum(mf.POSITION_BASE, prep["liq_cap"].to_numpy())
    target = float(v6_amount.mean())
    s_v6, avg_v6 = _backtest(prep, v6_amount, total_days)
    print(f"\nv6 等權平均下單金額（校準目標）：{target:,.0f}")

    # 四版校準 + 回測 ----------------------------------------------------
    results = [("v6現行（等權）", avg_v6, s_v6)]
    for name, matrix in VERSIONS.items():
        coef = prep["quad"].map(matrix).to_numpy(dtype=float)
        b = _calibrate(prep, coef, target)
        amount = _amounts(prep, coef, b)
        s, avg = _backtest(prep, amount, total_days)
        results.append((f"版本{name}", avg, s))

    print("\n" + "=" * 104)
    print("市值×流動性四象限倉位對比（報酬中性；基礎含轉倉價差修正）")
    print("=" * 104)
    print(f"{'版本':<16}| {'平均下單金額':>11} | {'交易筆數':>8} | {'總損益':>13} | "
          f"{'最大回撤':>13} | {'Calmar':>7} | {'勝率':>7} | {'調整後Sharpe':>11}")
    print("-" * 104)
    for label, avg, s in results:
        print(f"{label:<16}| {avg:>11,.0f} | {s['n_trades']:>8,} | "
              f"{s['total_pnl']:>13,.0f} | {s['max_drawdown']:>13,.0f} | "
              f"{s['calmar']:>7.2f} | {s['win_rate']:>7.2%} | "
              f"{s['adj_sharpe']:>11.4f}")

    print("\n" + "=" * 60)
    print("判斷")
    print("=" * 60)
    best = max(results[1:], key=lambda r: r[2]["calmar"])
    print(f"  四版中 Calmar 最高：{best[0]}（{best[2]['calmar']:.2f}）"
          f" vs v6 等權 {s_v6['calmar']:.2f}")
    if best[2]["calmar"] > s_v6["calmar"]:
        print("  → 有象限配置優於等權；惟仍須檢視係數是否具市場機制解釋、"
              "非單純過擬合（可比照 §3.18 的 review 標準）。")
    else:
        print("  → 無象限配置優於等權，四象限傾斜在此樣本未帶來改善。")


if __name__ == "__main__":
    main()
