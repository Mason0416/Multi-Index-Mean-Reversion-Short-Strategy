"""即時轉倉價差修正 vs 現行版：重跑 v6 等權策略對比。

用 data_loader.get_tx_data_roll_adjusted（實單相容、逐日即時修正）重判 TX region，
重跑目前策略（v6 等權倉位），與現行版（未做即時修正）對比 交易數/總損益/Calmar。

TX 期貨走 API（原始資料已快取 data/tx_futures_raw.csv → cache-only）；個股 cache-only。

執行：python rollover_realtime_check.py
"""

import pandas as pd
from dotenv import load_dotenv

import index_region_backtest as irb
import main_final as mf
from data_loader import get_tx_data, get_tx_data_roll_adjusted
from index_ablation import combo_stats


def run_v7(tx_df: pd.DataFrame, data: dict, api) -> dict:
    """以指定 TX 日線跑現行策略（注入 get_index_frames 使用的 TX 載入器），回傳 stats。"""
    orig = mf.get_tx_data_roll_adjusted
    mf.get_tx_data_roll_adjusted = lambda *_a, **_k: tx_df
    try:
        events = mf.get_final_events(api, data)
        trades = mf.build_final_trades(events, data)
    finally:
        mf.get_tx_data_roll_adjusted = orig
    total_days = len(mf.all_trading_days(data))
    stats = combo_stats(trades.sort_values(["date", "stock_id"]), total_days)
    stats["n_events"] = len(events)
    return stats


def main() -> None:
    """主流程：載入 → 現行 TX 與即時修正 TX 各跑一次 → 對比表。"""
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")

    tx_base = get_tx_data(irb.START_DATE, irb.END_DATE)
    print("\n--- 即時修正（僅當天重疊，use_fallback=False）---")
    tx_same = get_tx_data_roll_adjusted(irb.START_DATE, irb.END_DATE,
                                        verbose=False, use_fallback=False)
    print("--- 即時修正（含最近重疊日 fallback，use_fallback=True）---")
    tx_fb = get_tx_data_roll_adjusted(irb.START_DATE, irb.END_DATE,
                                      verbose=True, use_fallback=True)

    def _kdzg(df):
        r = irb.classify_regions(df[["open", "high", "low", "close"]])
        return set(r[r == "開低走高"].index)

    d_base, d_same, d_fb = _kdzg(tx_base), _kdzg(tx_same), _kdzg(tx_fb)
    print(f"\nTX 開低走高日數：現行 {len(d_base)}｜僅當天重疊 {len(d_same)}"
          f"｜含 fallback {len(d_fb)}"
          f"（fallback vs 現行：新增 {len(d_fb - d_base)}、"
          f"移除 {len(d_base - d_fb)}）")

    s_base = run_v7(tx_base, data, api)
    s_same = run_v7(tx_same, data, api)
    s_fb = run_v7(tx_fb, data, api)

    print("\n" + "=" * 78)
    print("v6 等權策略對比：現行版 vs 即時轉倉價差修正（僅當天重疊 / 含 fallback）")
    print("=" * 78)
    print(f"{'版本':<34}| {'交易筆數':>8} | {'總損益':>14} | {'Calmar':>7}")
    print("-" * 78)
    for label, st in [
        ("現行版（未修正）", s_base),
        ("即時修正版（僅當天重疊，48/137）", s_same),
        ("即時修正版（含最近重疊日 fallback，137/137）", s_fb),
    ]:
        print(f"{label:<34}| {st['n_trades']:>8,} | "
              f"{st['total_pnl']:>14,.0f} | {st['calmar']:>7.2f}")

    print("\n" + "=" * 60)
    print("結論（含 fallback vs 現行版）")
    print("=" * 60)
    print(f"  交易筆數：{s_base['n_trades']:,} → {s_fb['n_trades']:,}"
          f"（{s_fb['n_trades'] - s_base['n_trades']:+,}）")
    print(f"  總損益：{s_base['total_pnl']:,.0f} → {s_fb['total_pnl']:,.0f}"
          f"（{s_fb['total_pnl'] - s_base['total_pnl']:+,.0f}）")
    print(f"  Calmar：{s_base['calmar']:.2f} → {s_fb['calmar']:.2f}")


if __name__ == "__main__":
    main()
