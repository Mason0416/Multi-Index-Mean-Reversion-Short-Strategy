"""四維完整交叉 grid：指數組合 × 市值上限 × 周轉率下限 × Gap 範圍。

固定條件：
  - 強勢股：漲幅 5%~9.5%、可現股當沖賣
  - 停損 前日收盤 × 1.09、倉位 min(100萬, 當日開盤成交額 × 10%)、
    單邊滑價 0.15%、手續費六折 + 當沖稅二折

Grid（四維全交叉，共 3×4×3×4 = 144 組）：
  - 指數組合：TX / TPEx / TX+TPEx（不含 TAIEX，已確認為稀釋因子）
  - 市值上限：50億 / 100億 / 200億 / 不限
  - 周轉率下限：0.5% / 1% / 2%
  - Gap 範圍：-3%~不限 / -2%~4% / 0%~不限 / 不限(全部)

效率：gain 5-9.5% 強勢股（TX∪TPEx 訊號日、可當沖）只建一次交易，
附 gain/市值/周轉率/gap 與 TX/TPEx 旗標，各 144 組只是布林篩選。

輸出：output/full_grid.csv（依 Calmar 排序）、前 15 名、現行 v6 組合排名。

執行：python full_grid_search.py（cache-only）
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import index_region_backtest as irb
import main_final as mf
from data_loader import (
    calc_turnover,
    get_day_trading_suspension,
    load_market_value_multiple,
)
from index_ablation import combo_stats, index_kdzg_sets
from market_scanner import filter_day_trading_eligible

OUTPUT_DIR = "output"
MIN_SAMPLE = 30

INDEX_COMBOS = [
    ("TX", ["tx_ok"]),
    ("TPEx", ["tpex_ok"]),
    ("TX+TPEx", ["tx_ok", "tpex_ok"]),
]
MV_CAPS = [(50e8, "50億"), (100e8, "100億"), (200e8, "200億"), (None, "不限")]
TURN_MINS = [(0.005, "0.5%"), (0.01, "1%"), (0.02, "2%")]
GAP_RANGES = [
    (-0.03, None, "-3%~不限"), (-0.02, 0.04, "-2%~4%"),
    (0.0, None, "0%~不限"), (None, None, "不限"),
]

# 現行 v6 組合（用於查排名）
V6 = ("TX+TPEx", "200億", "1%", "-3%~不限")


def build_base(api, data: dict) -> pd.DataFrame:
    """建 gain 5-9.5% 強勢股（TX∪TPEx 訊號日、可當沖）交易，附指標與旗標。

    不套用市值/周轉率/Gap 濾網（留給各組合篩），並附每筆 TX/TPEx 是否
    開低走高的旗標。

    Args:
        api: DataLoader 實例。
        data: 個股 OHLCV 字典。

    Returns:
        DataFrame（event_date, date, stock_id, pnl, gain, market_value,
        turnover, gap, tx_ok, tpex_ok）。
    """
    all_gains = irb.build_all_gains(data)
    susp = get_day_trading_suspension(irb.START_DATE, irb.END_DATE)
    kdzg = index_kdzg_sets(api)
    tx, tpex = kdzg["TX"], kdzg["TPEx"]
    sig_union = tx | tpex

    ev = all_gains[(all_gains["gain"] >= mf.STRONG_STOCK_MIN)
                   & (all_gains["gain"] <= irb.STRONG_STOCK_MAX)
                   & all_gains["date"].isin(sig_union)]
    ev = filter_day_trading_eligible(ev[["date", "stock_id"]], susp)
    ev = ev.merge(all_gains, on=["date", "stock_id"], how="left")

    sids = sorted(ev["stock_id"].unique())
    mv = load_market_value_multiple(sids, irb.START_DATE, irb.END_DATE)
    turn = {sid: calc_turnover(data[sid], mv[sid])
            for sid in sids if sid in mv and sid in data}
    mv_vals, turn_vals = [], []
    for _, row in ev.iterrows():
        sid, d = row["stock_id"], row["date"]
        m = mv.get(sid)
        mv_vals.append(float(m.loc[d, "market_value"])
                       if (m is not None and d in m.index) else np.nan)
        ts = turn.get(sid)
        turn_vals.append(float(ts.loc[d])
                         if (ts is not None and d in ts.index) else np.nan)
    ev["market_value"] = mv_vals
    ev["turnover"] = turn_vals

    trades = irb._build_trades_position(  # noqa: SLF001
        ev[["date", "stock_id"]], data, mf.POSITION_BASE, mf.POSITION_VOL_FRAC,
        stop_loss_pct=irb.STOP_LOSS_PCT, gap_lo=float("-inf"),
        gap_hi=float("inf"))
    meta = ev.rename(columns={"date": "event_date"})
    trades = trades.merge(
        meta[["event_date", "stock_id", "gain", "market_value", "turnover"]],
        on=["event_date", "stock_id"], how="left")

    gaps = []
    for _, row in trades.iterrows():
        df = data[str(row["stock_id"])]
        pc = float(df.loc[row["event_date"], "close"])
        op = float(df.loc[row["date"], "open"])
        gaps.append((op - pc) / pc if pc > 0 else np.nan)
    trades["gap"] = gaps
    trades["tx_ok"] = trades["event_date"].isin(tx)
    trades["tpex_ok"] = trades["event_date"].isin(tpex)
    return trades


def run_grid(base: pd.DataFrame, total_days: int) -> pd.DataFrame:
    """跑 144 組四維交叉，回傳結果 DataFrame（未排序）。

    Args:
        base: build_base 輸出。
        total_days: 全市場交易日數。

    Returns:
        DataFrame，一列一組合（中文欄名）。
    """
    rows = []
    n = 0
    total = (len(INDEX_COMBOS) * len(MV_CAPS) * len(TURN_MINS)
             * len(GAP_RANGES))
    for idx_label, flag_cols in INDEX_COMBOS:
        idx_mask = pd.Series(True, index=base.index)
        for fc in flag_cols:
            idx_mask &= base[fc]
        for cap, cap_label in MV_CAPS:
            for tmin, tmin_label in TURN_MINS:
                for glo, ghi, gap_label in GAP_RANGES:
                    m = idx_mask & (base["turnover"] >= tmin)
                    if cap is not None:
                        m &= base["market_value"] <= cap
                    if glo is not None:
                        m &= base["gap"] >= glo
                    if ghi is not None:
                        m &= base["gap"] < ghi
                    s = combo_stats(base[m], total_days)
                    rows.append({
                        "指數組合": idx_label, "市值上限": cap_label,
                        "周轉率下限": tmin_label, "Gap範圍": gap_label,
                        "交易筆數": s["n_trades"], "觸發天數": s["n_days"],
                        "總損益": round(s["total_pnl"]),
                        "最大回撤": round(s["max_drawdown"]),
                        "Calmar": s["calmar"], "勝率": s["win_rate"],
                        "調整後Sharpe": s["adj_sharpe"],
                        "均比損益": round(s["avg_pnl"]),
                        "樣本不足": s["n_trades"] < MIN_SAMPLE,
                    })
                    n += 1
                    if n % 10 == 0:
                        print(f"  進度 {n}/{total} 組...")
    return pd.DataFrame(rows)


def _fmt(r: pd.Series) -> str:
    """把一列結果格式化為單行。"""
    calmar = "NaN" if pd.isna(r["Calmar"]) else f"{r['Calmar']:.2f}"
    weak = " ⚠樣本不足" if r["樣本不足"] else ""
    return (f"{r['指數組合']:<8} × 市值≤{r['市值上限']:<4} × 周轉≥{r['周轉率下限']:<4}"
            f" × Gap {r['Gap範圍']:<8} | 筆數 {r['交易筆數']:>5} | "
            f"總損益 {r['總損益']:>12,} | 回撤 {r['最大回撤']:>12,} | "
            f"Calmar {calmar:>6} | 勝率 {r['勝率']:.2%} | "
            f"Sharpe {r['調整後Sharpe']:.3f} | 均比 {r['均比損益']:>6,}{weak}")


def main() -> None:
    """主流程：建 base → 跑 144 組 → 排序存 CSV、印前15、查 v6 排名。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    base = build_base(api, data)
    print(f"基礎交易（漲幅5-9.5%、TX∪TPEx 訊號日、可當沖）：{len(base)} 筆")
    print(f"開始跑 {len(INDEX_COMBOS) * len(MV_CAPS) * len(TURN_MINS) * len(GAP_RANGES)} 組四維交叉...")

    df = run_grid(base, total_days)
    df = df.sort_values("Calmar", ascending=False,
                        na_position="last").reset_index(drop=True)

    csv_path = os.path.join(OUTPUT_DIR, "full_grid.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[csv] 已存 {len(df)} 組結果 {csv_path}")

    print("\n" + "=" * 60)
    print("前 15 名（依 Calmar；* 為樣本不足）")
    print("=" * 60)
    for i, (_, r) in enumerate(df.head(15).iterrows(), start=1):
        print(f"{i:>2}. {_fmt(r)}")

    # 現行 v6 組合排名
    v6_mask = ((df["指數組合"] == V6[0]) & (df["市值上限"] == V6[1])
               & (df["周轉率下限"] == V6[2]) & (df["Gap範圍"] == V6[3]))
    print("\n" + "=" * 60)
    print("現行 v6 組合排名")
    print("=" * 60)
    if v6_mask.any():
        rank = int(df.index[v6_mask][0]) + 1
        r = df[v6_mask].iloc[0]
        print(f"v6（{' / '.join(V6)}）在 144 組中排第 {rank} 名")
        print(f"  {_fmt(r)}")
        if rank > 1:
            print(f"\n排名更高的 {rank - 1} 組（Calmar 高於 v6）：")
            for i, (_, rr) in enumerate(df.head(rank - 1).iterrows(), start=1):
                print(f"  {i:>2}. {_fmt(rr)}")
        else:
            print("\nv6 即為 144 組中 Calmar 最高者。")
    else:
        print("[警告] 未在結果中找到 v6 組合。")


if __name__ == "__main__":
    main()
