"""跌停鎖利機制：觸及跌停立即以跌停價回補出場，測試對 v7 的影響。

在 v7 完整基礎上，出場邏輯新增一條：
  跌停價 = 前日收盤 × 0.9；判定容差 0.995（low <= 跌停價/0.995 視為觸及）。
  身為做空回補方（買方），跌停鎖死時相對容易買到，故假設能以跌停價成交。

出場優先順序（同一天可能同時觸及停損與跌停）：
  1. high >= 停損價（前日收盤×1.09）→ 停損出場（保守：最壞情況優先）
  2. low  <= 跌停價（容差內）      → 跌停鎖利，以跌停價回補
  3. 皆未觸及                       → 收盤價出場（含滑價）

其餘沿用 v7 基礎條件（TX AND TPEx 開低走高、漲幅5-9.5%、市值≤200億、
周轉≥1%、Gap -3%~不限、連續函數市值倉位、滑價、手續費）。

另印出：跌停鎖利觸發的那些交易，若「不」提前回補、續抱到收盤才出場的損益，
用以對比「提前鎖利 vs 讓它跌到收盤」何者較優。

執行：python stop_at_limitdown.py（cache-only）
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import full_grid_search as fg
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats

LIMIT_DOWN_PCT = 0.9        # 跌停 = 前日收盤 × 0.9
LD_TOLERANCE = 0.995        # 判定容差：low <= 跌停價 / 0.995 即視為觸及


def build_prep(v6_events: pd.DataFrame, data: dict) -> pd.DataFrame:
    """走訪 v7 事件一次，記市值與倉位/出場所需的 OHLC 與流動性上限。"""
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
            "low": float(bar["low"]), "close": float(bar["close"]),
            "prev_close": prev_close,
            "liq_cap": irb._bar_volume(bar) * open_ * mf.POSITION_VOL_FRAC,  # noqa: SLF001
        })
    return pd.DataFrame(rows)


def _shares(prep: pd.DataFrame) -> tuple:
    """v7 連續函數市值倉位下的進場價與股數（固定校準常數 mf.MCAP_K）。"""
    mult = np.clip(prep["market_value"].to_numpy() / mf.MCAP_REF,
                   mf.MCAP_MULT_LO, mf.MCAP_MULT_HI)
    amount = np.minimum(mf.POSITION_BASE * mf.MCAP_K * mult,
                        prep["liq_cap"].to_numpy())
    entry = prep["open"].to_numpy() * (1 - irb.SLIPPAGE_PCT)
    shares = np.floor(amount / entry).astype("int64")
    return entry, shares


def _pnl(entry: np.ndarray, exit_price: np.ndarray,
         shares: np.ndarray) -> np.ndarray:
    """做空單筆淨損益：(進-出)×股數 - 手續費 - 當沖稅。"""
    gross = (entry - exit_price) * shares
    cost = ((entry + exit_price) * shares * irb.FEE_RATE
            + entry * shares * irb.EFFECTIVE_TAX_RATE)
    return gross - cost


def backtest(prep: pd.DataFrame, total_days: int, use_limitdown: bool) -> dict:
    """回測；回傳 stats 並附觸發次數與（跌停組）續抱到收盤的對照損益。"""
    entry, shares = _shares(prep)
    keep = shares >= 1
    p = prep[keep].reset_index(drop=True)
    ent = entry[keep]
    sh = shares[keep].astype(float)

    high = p["high"].to_numpy()
    low = p["low"].to_numpy()
    close = p["close"].to_numpy()
    prev_close = p["prev_close"].to_numpy()

    stop_price = prev_close * (1 + irb.STOP_LOSS_PCT)
    ld_price = prev_close * LIMIT_DOWN_PCT
    close_exit = close * (1 + irb.SLIPPAGE_PCT)

    hit_stop = high >= stop_price
    hit_ld = (low <= ld_price / LD_TOLERANCE) & (~hit_stop) if use_limitdown \
        else np.zeros(len(p), dtype=bool)

    # 出場價：停損優先 → 跌停鎖利 → 收盤
    exit_price = np.where(hit_stop, stop_price,
                          np.where(hit_ld, ld_price, close_exit))

    pnl = _pnl(ent, exit_price, sh)
    trades = pd.DataFrame({
        "event_date": p["event_date"].to_numpy(), "date": p["date"].to_numpy(),
        "stock_id": p["stock_id"].to_numpy(), "pnl": pnl.astype(float),
    })
    stats = combo_stats(trades.sort_values(["date", "stock_id"]), total_days)
    stats["n_stop"] = int(hit_stop.sum())
    stats["n_ld"] = int(hit_ld.sum())

    # 對照：跌停鎖利那批若續抱到收盤才出場的損益（其自身未觸停損）
    if use_limitdown and hit_ld.any():
        pnl_locked = _pnl(ent[hit_ld], ld_price[hit_ld], sh[hit_ld]).sum()
        pnl_toclose = _pnl(ent[hit_ld], close_exit[hit_ld], sh[hit_ld]).sum()
        stats["ld_locked_pnl"] = float(pnl_locked)
        stats["ld_toclose_pnl"] = float(pnl_toclose)
    else:
        stats["ld_locked_pnl"] = 0.0
        stats["ld_toclose_pnl"] = 0.0
    return stats


def main() -> None:
    """主流程：建 prep → v7原版 + 跌停鎖利版 → 對比表 + 鎖利對照。"""
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    base = fg.build_base(api, data)
    v6 = base[base["tx_ok"] & base["tpex_ok"]
              & (base["market_value"] <= 200e8) & (base["turnover"] >= 0.01)
              & (base["gap"] >= mf.GAP_LO)].copy()
    print(f"v7 基礎事件：{len(v6)} 筆")
    prep = build_prep(v6, data)

    s_v7 = backtest(prep, total_days, use_limitdown=False)
    s_ld = backtest(prep, total_days, use_limitdown=True)

    print("\n" + "=" * 118)
    print("對比表（v7 基礎條件；跌停鎖利 = 觸及前日收盤×0.9 即以跌停價回補）")
    print("=" * 118)
    header = (f"{'版本':<20}| {'交易筆數':>8} | {'跌停鎖利':>8} | {'停損觸發':>8}"
              f" | {'總損益':>13} | {'最大回撤':>13} | {'Calmar':>7} | "
              f"{'勝率':>7} | {'調整後Sharpe':>11}")
    print(header)
    print("-" * 118)
    for label, s in [("v7原版（無跌停鎖利）", s_v7), ("跌停鎖利版", s_ld)]:
        ld_cell = "—" if s is s_v7 else f"{s['n_ld']:>8,}"
        print(f"{label:<20}| {s['n_trades']:>8,} | {ld_cell:>8} | "
              f"{s['n_stop']:>8,} | {s['total_pnl']:>13,.0f} | "
              f"{s['max_drawdown']:>13,.0f} | {s['calmar']:>7.2f} | "
              f"{s['win_rate']:>7.2%} | {s['adj_sharpe']:>11.4f}")

    print("\n" + "=" * 60)
    print("跌停鎖利觸發交易：提前鎖利 vs 續抱到收盤")
    print("=" * 60)
    n_ld = s_ld["n_ld"]
    locked = s_ld["ld_locked_pnl"]
    toclose = s_ld["ld_toclose_pnl"]
    print(f"  觸發筆數：{n_ld:,}")
    print(f"  (A) 提前以跌停價鎖利：{locked:>15,.0f}")
    print(f"  (B) 續抱到收盤才出場：{toclose:>15,.0f}")
    print(f"  差額 (A - B)：       {locked - toclose:>15,.0f}")
    if n_ld:
        print(f"  每筆平均差額：       {(locked - toclose) / n_ld:>15,.0f}")
    if locked >= toclose:
        print("  → 提前鎖利較優：跌停後多會反彈（收盤高於跌停價），"
              "鎖在跌停價賺更多。")
    else:
        print("  → 續抱較優：跌停後多續弱（收盤更低），提前回補反而少賺；"
              "此機制在本樣本不划算。")


if __name__ == "__main__":
    main()
