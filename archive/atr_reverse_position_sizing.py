"""反向 ATR 倉位：部位 ∝ ATR%（高波動大部位），與原 ATR 版相反。

ATR 計算同前（進場前 14 日 True Range 均值，ATR% = ATR / 進場價）。
反向倉位公式：
    理論下單金額 = 固定基準金額 × ATR% × 倍數   （乘以 ATR%，波動越大越大）
    實際下單金額 = min(理論下單金額, 當日開盤成交額 × 10%)
    實際股數 = 無條件捨去(實際下單金額 / 進場價)；< 1 股略過

先以全部交易的 ATR% 中位數校準「基準金額 × 倍數」，
使中位數下單金額 ≈ 100萬（與 v6 同量級）。其餘沿用 v6 基礎條件。

輸出：v6 原版 vs 反向 ATR 版 vs 原 ATR 版 對比表（cache-only）。

執行：python atr_reverse_position_sizing.py
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import atr_position_sizing as ap
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

OUTPUT_DIR = "output"
ATR_DAYS = 14
VOL_FRAC = mf.POSITION_VOL_FRAC          # 開盤成交額上限係數 10%
TARGET_MEDIAN_AMOUNT = 1_000_000         # 校準目標：中位數下單金額 ≈ 100萬


def prepare(events: pd.DataFrame, data: dict) -> tuple:
    """iterate 事件，算每筆倉位所需原始量（含 ATR%），套 Gap/ATR 濾網。

    Args:
        events: v6 事件 (date, stock_id)。
        data: 個股 OHLCV 字典。

    Returns:
        (DataFrame[event_date, date, stock_id, open, high, close, prev_close,
        atr_pct, liq_cap], n_skip_atr)。
    """
    rows = []
    n_skip = 0
    need = ATR_DAYS + 1
    for _, row in events.iterrows():
        event_date = pd.Timestamp(row["date"])
        stock_id = str(row["stock_id"])
        df = data.get(stock_id)
        if df is None:
            continue
        pos = df.index.searchsorted(event_date, side="right")
        if pos >= len(df.index):
            continue
        prev_close = irb._prev_close(df, pos)  # noqa: SLF001
        bar = df.loc[df.index[pos]]
        open_ = float(bar["open"])
        high = float(bar["high"])
        close = float(bar["close"])
        if open_ <= 0 or close <= 0 or prev_close != prev_close or prev_close <= 0:
            continue
        if (open_ - prev_close) / prev_close < mf.GAP_LO:   # Gap -3%~不限
            continue
        if pos < need:
            n_skip += 1
            continue
        w = df.iloc[pos - need:pos]
        h = w["high"].to_numpy(dtype=float)
        low = w["low"].to_numpy(dtype=float)
        c = w["close"].to_numpy(dtype=float)
        pc = c[:-1]
        tr = np.maximum.reduce([h[1:] - low[1:], np.abs(h[1:] - pc),
                                np.abs(low[1:] - pc)])
        atr = float(np.mean(tr))
        if not np.isfinite(atr) or atr <= 0:
            n_skip += 1
            continue
        atr_pct = atr / open_
        if atr_pct <= 0:
            n_skip += 1
            continue
        rows.append({
            "event_date": event_date, "date": df.index[pos],
            "stock_id": stock_id, "open": open_, "high": high, "close": close,
            "prev_close": prev_close, "atr_pct": atr_pct,
            "liq_cap": irb._bar_volume(bar) * open_ * VOL_FRAC,  # noqa: SLF001
        })
    return pd.DataFrame(rows), n_skip


def build_from_amount(prep: pd.DataFrame, amount: np.ndarray) -> pd.DataFrame:
    """給定每筆下單金額，套流動性上限 + 前日收盤停損，回傳交易（含 pnl）。"""
    p = prep.copy()
    p["amount"] = np.minimum(amount, p["liq_cap"].to_numpy())
    entry = p["open"] * (1 - irb.SLIPPAGE_PCT)
    p["shares"] = np.floor(p["amount"] / entry).astype("int64")
    p = p[p["shares"] >= 1].copy()

    entry = p["open"] * (1 - irb.SLIPPAGE_PCT)
    stop_price = p["prev_close"] * (1 + irb.STOP_LOSS_PCT)
    exit_price = np.where(p["high"] >= stop_price, stop_price,
                          p["close"] * (1 + irb.SLIPPAGE_PCT))
    gross = (entry - exit_price) * p["shares"]
    cost = ((entry + exit_price) * p["shares"] * irb.FEE_RATE
            + entry * p["shares"] * irb.EFFECTIVE_TAX_RATE)
    p["pnl"] = (gross - cost).astype(float)
    return p[["event_date", "date", "stock_id", "pnl"]]


def print_comparison(rows: list) -> None:
    """印出倉位方式對比表。"""
    print("\n" + "=" * 100)
    print("反向 ATR 倉位對比（v6 基礎條件：TX AND TPEx、漲幅5-9.5%、市值≤200億、"
          "周轉≥1%、Gap -3%~不限）")
    print("=" * 100)
    print(f"{'版本':<30}| {'交易筆數':>6} | {'總損益':>13} | {'最大回撤':>13} | "
          f"{'Calmar':>7} | {'勝率':>7} | {'調整後Sharpe':>11} | {'均比損益':>9}")
    print("-" * 100)
    for label, s in rows:
        wr = f"{s['win_rate']:.2%}" if s["n_trades"] else "-"
        calmar = "NaN" if s["calmar"] != s["calmar"] else f"{s['calmar']:.2f}"
        print(f"{label:<30}| {s['n_trades']:>6} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {calmar:>7} | {wr:>7} | "
              f"{s['adj_sharpe']:>11.4f} | {s['avg_pnl']:>9,.0f}")


def main() -> None:
    """主流程：ATR% 統計 → 校準 → 反向 ATR 回測 → 對比。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    events = mf.get_final_events(api, data)
    print(f"v6 觸發事件：{len(events)} 筆")

    prep, n_skip = prepare(events, data)
    print(f"ATR 資料不足 14 天略過：{n_skip} 筆；可計算 ATR 的交易：{len(prep)} 筆")

    atr_pct = prep["atr_pct"]
    print("\n" + "=" * 48)
    print(f"1) ATR% 描述性統計（{len(prep)} 筆）")
    print("=" * 48)
    print(f"  mean   : {atr_pct.mean():.4%}")
    print(f"  median : {atr_pct.median():.4%}")
    print(f"  min    : {atr_pct.min():.4%}")
    print(f"  max    : {atr_pct.max():.4%}")

    med = float(atr_pct.median())
    k = TARGET_MEDIAN_AMOUNT / med         # 基準金額 × 倍數
    print("\n" + "=" * 48)
    print("2) 校準：中位數下單金額 ≈ 100萬")
    print("=" * 48)
    print(f"  中位數 ATR% = {med:.4%}")
    print(f"  需 基準金額 × 倍數 = 100萬 / 中位數ATR% = {k:,.0f}")
    print(f"  採用：基準金額 {k / 2:,.0f} × 倍數 2（乘積 = {k:,.0f}）")

    # 反向 ATR：amount = k × atr_pct（= 基準 × 倍數 × ATR%）
    rev = build_from_amount(prep, (k * prep["atr_pct"]).to_numpy())
    s_rev = combo_stats(rev.sort_values(["date", "stock_id"]), total_days)

    # v6 原版
    v6 = irb._build_trades_position(  # noqa: SLF001
        events, data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT, gap_lo=mf.GAP_LO, gap_hi=float("inf"))
    s_v6 = combo_stats(v6.sort_values(["date", "stock_id"]), total_days)

    # 原 ATR 版（供對照）
    atr, _ = ap.build_atr_trades(events, data)
    s_atr = combo_stats(atr.sort_values(["date", "stock_id"]), total_days)

    print(f"\n反向 ATR 版平均下單金額："
          f"{np.minimum(k * prep['atr_pct'], prep['liq_cap']).mean():,.0f}")
    print_comparison([
        ("v6原版（固定100萬）", s_v6),
        ("反向ATR版（高波動大部位）", s_rev),
        ("原ATR版（供對照）", s_atr),
    ])


if __name__ == "__main__":
    main()
