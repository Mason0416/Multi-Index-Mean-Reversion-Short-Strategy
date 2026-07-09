"""ATR（波動度目標）倉位 vs v6 固定金額倉位對比（v6 基礎條件）。

倉位公式改為波動度目標（固定風險）：
    ATR = 進場前 14 日（不含進場當日）True Range 的簡單移動平均
    True Range = max(high-low, |high-prev_close|, |low-prev_close|)
    ATR% = ATR / 進場價（開盤價）
    理論下單金額 = 固定風險金額(100,000) / (ATR% × ATR倍數(2))
    實際下單金額 = min(理論下單金額, 當日開盤成交額 × 10%)
    實際股數 = 無條件捨去(實際下單金額 / 進場價)；< 1 股略過

其餘完全沿用 v6：訊號 TX AND TPEx（TPEx 09:07）、漲幅5-9.5%、市值≤200億、
周轉≥1%、Gap -3%~不限、停損 前日收盤×1.09、滑價0.15%、手續費六折+當沖稅、
可現股當沖賣。ATR 資料不足 14 天者該筆略過並計數。

輸出：v6 原版 vs ATR 調整版對比表（cache-only）。

執行：python atr_position_sizing.py
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

OUTPUT_DIR = "output"
RISK_AMOUNT = 100_000          # 固定風險金額
ATR_MULT = 2                   # ATR 倍數
ATR_DAYS = 14                  # ATR 均線天數
VOL_FRAC = mf.POSITION_VOL_FRAC  # 開盤成交額上限係數 10%


def build_atr_trades(events: pd.DataFrame, data: dict,
                     risk_amount: float = RISK_AMOUNT) -> tuple:
    """以 ATR 波動度目標倉位建交易（v6 其餘條件），回傳 (trades, atr不足筆數)。

    Args:
        events: v6 事件 (date, stock_id)（mf.get_final_events 輸出）。
        data: 個股 OHLCV 字典。
        risk_amount: 固定風險金額（下單金額 = risk_amount /(ATR% × ATR_MULT)）。

    Returns:
        (DataFrame（event_date, date, stock_id, pnl, theoretical, liq_cap）,
        n_skip_atr)；theoretical=ATR 公式原始金額、liq_cap=開盤量 10% 上限。
    """
    records = []
    n_skip_atr = 0
    need = ATR_DAYS + 1        # 14 個 TR 需 15 列（含前一日 close）

    for _, row in events.iterrows():
        event_date = pd.Timestamp(row["date"])
        stock_id = str(row["stock_id"])
        df = data.get(stock_id)
        if df is None:
            continue
        pos = df.index.searchsorted(event_date, side="right")
        if pos >= len(df.index):
            continue
        prev_close = irb._prev_close(df, pos)  # noqa: SLF001（進出場日前一日收盤）
        bar = df.loc[df.index[pos]]
        open_ = float(bar["open"])
        high = float(bar["high"])
        close = float(bar["close"])
        if open_ <= 0 or close <= 0:
            continue
        if prev_close != prev_close or prev_close <= 0:
            continue

        gap = (open_ - prev_close) / prev_close
        if gap < mf.GAP_LO:          # Gap -3%~不限
            continue

        # ATR：進場前 14 日（不含進場當日）
        if pos < need:
            n_skip_atr += 1
            continue
        w = df.iloc[pos - need:pos]  # 15 列：index[pos-15..pos-1]
        h = w["high"].to_numpy(dtype=float)
        low = w["low"].to_numpy(dtype=float)
        c = w["close"].to_numpy(dtype=float)
        pc = c[:-1]                  # 前一日收盤（對應第 1..14 列）
        tr = np.maximum.reduce([h[1:] - low[1:],
                                np.abs(h[1:] - pc),
                                np.abs(low[1:] - pc)])
        atr = float(np.mean(tr))
        if not np.isfinite(atr) or atr <= 0:
            n_skip_atr += 1
            continue
        atr_pct = atr / open_
        if atr_pct <= 0:
            n_skip_atr += 1
            continue

        # 波動度目標倉位
        theoretical = risk_amount / (atr_pct * ATR_MULT)
        liq_cap = irb._bar_volume(bar) * open_ * VOL_FRAC  # noqa: SLF001
        amount = min(theoretical, liq_cap)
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
                        "theoretical": float(theoretical),
                        "liq_cap": float(liq_cap)})

    trades = pd.DataFrame(records, columns=["event_date", "date", "stock_id",
                                            "pnl", "theoretical", "liq_cap"])
    return trades, n_skip_atr


def print_comparison(rows: list) -> None:
    """印出 v6 原版 vs ATR 調整版對比表。

    Args:
        rows: list of (版本標籤, stats dict)。
    """
    print("\n" + "=" * 100)
    print("倉位方式對比（v6 基礎條件：TX AND TPEx、漲幅5-9.5%、市值≤200億、"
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


def main() -> None:
    """主流程：建 v6 與 ATR 兩版交易 → 對比表。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    events = mf.get_final_events(api, data)   # TX AND TPEx + v6 濾網
    print(f"v6 觸發事件：{len(events)} 筆")

    # v6 原版（固定 100 萬 × 開盤量 10% 上限）
    v6 = irb._build_trades_position(  # noqa: SLF001
        events, data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT, gap_lo=mf.GAP_LO, gap_hi=float("inf"))
    s_v6 = combo_stats(v6.sort_values(["date", "stock_id"]), total_days)

    # ATR 調整版
    atr, n_skip = build_atr_trades(events, data)
    print(f"ATR 資料不足 14 天而略過：{n_skip} 筆；ATR 版成交：{len(atr)} 筆")
    s_atr = combo_stats(atr.sort_values(["date", "stock_id"]), total_days)

    print_comparison([
        ("v6原版（固定100萬×開盤量10%）", s_v6),
        ("ATR調整版（風險10萬÷2ATR）", s_atr),
    ])


if __name__ == "__main__":
    main()
