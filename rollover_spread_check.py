"""台指期轉倉價差檢查：用真實跨合約價差修正 TX 轉倉日 region，重跑 v7。

動機：
  classify_regions 以「當日 open vs 前日 close」判定開高/開低。TX 近月序列
  在轉倉日會從舊合約跳到新合約，兩者因遠近月基差（contango/backwardation）
  存在價位落差；此落差污染了「轉倉日」當天的 open-vs-前日close 比較，可能誤判
  該日的開高/開低（進而影響 開低走高 訊號）。日內的 close-vs-open 屬同一合約、
  不受影響，故「只有轉倉日的 region 可能改變」。

作法：
  1. 從 TaiwanFuturesDaily 原始資料（全合約、非只取近月）建每日近月序列
     （日盤 position、排除價差組合、取當日成交量最大者＝近月，與 get_tx_data 一致）。
  2. 轉倉日 = 近月合約較前一交易日改變之日；當日同時取
       舊近月（前一日的近月合約）收盤 與 新近月（當日的近月合約）收盤，
       價差 = 新近月收盤 - 舊近月收盤（皆為同一轉倉日的收盤，基準一致）。
  3. 印出所有轉倉日價差清單 + 描述性統計。
  4. 以累積價差回補（Panama back-adjust）修正整條 TX 序列，使轉倉日 open/close
     與前日 close 落在同一基準上（等價於：對轉倉當日之後各日整段平移 -價差）。
  5. 用修正後 TX 重判 region、重跑 v7，輸出對比表。

TX 期貨仍走 API（get_tx_data 本就如此）；個股一律 cache-only。原始期貨資料
會快取到 data/tx_futures_raw.csv，之後重跑即 cache-only。

執行：python rollover_spread_check.py
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import index_region_backtest as irb
import main_final as mf
from data_loader import _get_loader
from index_ablation import combo_stats

RAW_CACHE = os.path.join(irb.DATA_DIR, "tx_futures_raw.csv")


def fetch_raw_futures() -> pd.DataFrame:
    """取 TX 全合約日盤原始資料（帶本地快取），排除價差組合與零量。"""
    if os.path.exists(RAW_CACHE):
        raw = pd.read_csv(RAW_CACHE, dtype={"contract_date": str})
        print(f"[raw] cache 命中：{RAW_CACHE}（{len(raw)} 筆）")
    else:
        api = _get_loader()
        raw = api.taiwan_futures_daily(
            futures_id="TX", start_date=irb.START_DATE, end_date=irb.END_DATE)
        raw = raw[["date", "contract_date", "trading_session",
                   "open", "max", "min", "close", "volume"]].copy()
        raw["contract_date"] = raw["contract_date"].astype(str)
        os.makedirs(irb.DATA_DIR, exist_ok=True)
        raw.to_csv(RAW_CACHE, index=False)
        print(f"[raw] 已抓取並快取：{RAW_CACHE}（{len(raw)} 筆）")

    raw = raw[raw["trading_session"] == "position"]
    raw = raw[~raw["contract_date"].str.contains("/")]
    raw = raw[raw["volume"] > 0].copy()
    raw["date"] = pd.to_datetime(raw["date"])
    return raw


def build_near(raw: pd.DataFrame) -> pd.DataFrame:
    """每交易日取成交量最大合約＝近月，回傳標準 OHLC + near_contract 欄。"""
    idx = raw.groupby("date")["volume"].idxmax()
    near = raw.loc[idx].copy()
    near = near.rename(columns={"max": "high", "min": "low",
                                "contract_date": "near_contract"})
    near = near.set_index("date").sort_index()
    for c in ("open", "high", "low", "close"):
        near[c] = near[c].astype(float)
    return near[["open", "high", "low", "close", "near_contract"]]


def compute_rolls(raw: pd.DataFrame, near: pd.DataFrame) -> pd.DataFrame:
    """找轉倉日並算跨合約價差。

    轉倉日 = 近月（成交量最大合約）較前一交易日改變之日 t（＝新近月首度成為近月）。
    價差則量在「前一交易日 t-1」——當天舊近月仍是近月、新近月為次近月，兩者同時
    掛牌交易，基差可於同一天觀測（新近月收盤 - 舊近月收盤）。實務上量最大的近月
    常在結算日後一日才跳轉，故若在 t 當天量舊合約多半已下市；改量在 t-1 的重疊日
    可對幾乎所有轉倉日取得有效價差。回傳含 basis_date（量價差之日）。
    """
    close_lookup = raw.set_index(["date", "contract_date"])["close"].astype(float)
    dates = list(near.index)
    prev_contract = near["near_contract"].shift(1)
    changed = [d for d in near.index
               if prev_contract.loc[d] == prev_contract.loc[d]
               and near.loc[d, "near_contract"] != prev_contract.loc[d]]

    rows = []
    for d in changed:
        t_prev = dates[dates.index(d) - 1]                # 重疊觀測日
        old_c = str(prev_contract.loc[d])                 # t-1 的近月
        new_c = str(near.loc[d, "near_contract"])         # t 起的新近月
        old_close = float(near.loc[t_prev, "close"])      # 舊近月＝t-1 近月收盤
        try:
            new_close = float(close_lookup.loc[(t_prev, new_c)])  # 新近月 t-1 收盤
        except KeyError:
            new_close = np.nan                            # 新合約 t-1 尚無報價
        rows.append({
            "date": d, "basis_date": t_prev,
            "old_contract": old_c, "new_contract": new_c,
            "old_close": old_close, "new_close": new_close,
            "spread": new_close - old_close,
        })
    return pd.DataFrame(rows)


def back_adjust(near: pd.DataFrame, rolls: pd.DataFrame) -> pd.DataFrame:
    """累積價差回補：對每個轉倉日(含)之後整段 -= 該日價差，得連續序列。

    只在有效價差（舊合約當日有報價）時回補；轉倉日 region 因此回到「同一
    基準」下判定。回補為每段常數平移，段內日間差分不變，僅移除轉倉跳空。
    """
    offset = pd.Series(0.0, index=near.index)
    valid = rolls.dropna(subset=["spread"])
    for _, r in valid.iterrows():
        offset.loc[near.index >= r["date"]] += r["spread"]

    adj = near.copy()
    for c in ("open", "high", "low", "close"):
        adj[c] = adj[c] - offset
    return adj[["open", "high", "low", "close"]]


def run_v7(tx_df: pd.DataFrame, data: dict, api) -> dict:
    """以指定 TX 日線跑 v7（注入 get_index_frames 使用的 TX 載入器），回傳 stats。"""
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


def _tx_kdzg_days(tx_df: pd.DataFrame) -> set:
    """該 TX 序列的『開低走高』日集合（供轉倉日 region 變化診斷）。"""
    r = irb.classify_regions(tx_df)
    return set(r[r == "開低走高"].index)


def main() -> None:
    """主流程：原始→近月→轉倉價差→統計→回補→重跑 v7 對比。"""
    load_dotenv()
    api = irb.get_loader()

    raw = fetch_raw_futures()
    near = build_near(raw)
    print(f"近月序列交易日數：{len(near)}（{near.index.min().date()} ~ "
          f"{near.index.max().date()}）")

    rolls = compute_rolls(raw, near)
    valid = rolls.dropna(subset=["spread"])

    # 3) 轉倉日價差清單 + 描述性統計 ------------------------------------
    print("\n" + "=" * 78)
    print(f"轉倉日價差清單（共 {len(rolls)} 個轉倉日；有效價差 {len(valid)} 個）")
    print("=" * 78)
    print(f"{'轉倉日':<12} | {'基準日':<12} | {'舊近月':>7} | {'新近月':>7} | "
          f"{'舊收盤':>9} | {'新收盤':>9} | {'價差':>7}")
    print("-" * 90)
    for _, r in rolls.iterrows():
        nc = f"{r['new_close']:>9.1f}" if r["new_close"] == r["new_close"] \
            else f"{'NA':>9}"
        sp = f"{r['spread']:>7.1f}" if r["spread"] == r["spread"] \
            else f"{'NA':>7}"
        print(f"{str(r['date'].date()):<12} | {str(r['basis_date'].date()):<12} | "
              f"{r['old_contract']:>7} | {r['new_contract']:>7} | "
              f"{r['old_close']:>9.1f} | {nc} | {sp}")

    s = valid["spread"]
    print("\n" + "=" * 48)
    print("價差描述性統計（點）")
    print("=" * 48)
    print(f"  筆數    ：{len(s)}")
    print(f"  平均    ：{s.mean():>8.2f}")
    print(f"  標準差  ：{s.std():>8.2f}")
    print(f"  最小    ：{s.min():>8.1f}")
    print(f"  25%     ：{s.quantile(0.25):>8.1f}")
    print(f"  中位數  ：{s.median():>8.1f}")
    print(f"  75%     ：{s.quantile(0.75):>8.1f}")
    print(f"  最大    ：{s.max():>8.1f}")
    print(f"  絕對值平均：{s.abs().mean():>8.2f}")
    print(f"  正價差(新>舊)：{(s > 0).sum()} 天；負價差：{(s < 0).sum()} 天")

    # 4) 回補 -----------------------------------------------------------
    adj = back_adjust(near, rolls)
    base_tx = near[["open", "high", "low", "close"]]

    days_raw = _tx_kdzg_days(base_tx)
    days_adj = _tx_kdzg_days(adj)
    roll_dates = set(rolls["date"])
    added = sorted((days_adj - days_raw))
    removed = sorted((days_raw - days_adj))
    print("\n" + "=" * 60)
    print("回補對 TX『開低走高』的影響（理論上只可能發生在轉倉日）")
    print("=" * 60)
    print(f"  原始開低走高日數：{len(days_raw)}；回補後：{len(days_adj)}")
    print(f"  新增（回補後才成立）：{len(added)} 天"
          + (f" → {[str(d.date()) for d in added]}" if added else ""))
    print(f"  移除（回補後不再成立）：{len(removed)} 天"
          + (f" → {[str(d.date()) for d in removed]}" if removed else ""))
    non_roll = [d for d in (added + removed) if d not in roll_dates]
    print(f"  其中落在『非轉倉日』的變化：{len(non_roll)} 天"
          + ("（符合預期＝0）" if not non_roll else f" ⚠ {non_roll}"))

    # 5) 重跑 v7 對比 ---------------------------------------------------
    data = irb.load_stock_data_cache_only()
    print(f"\n個股 cache-only 載入：{len(data)} 檔")
    s_raw = run_v7(base_tx, data, api)
    s_adj = run_v7(adj, data, api)

    print("\n" + "=" * 104)
    print("v7 策略對比：原始 TX（近月序列，有轉倉跳空）vs 轉倉價差回補後 TX")
    print("=" * 104)
    print(f"{'版本':<26}| {'觸發事件':>8} | {'交易筆數':>8} | {'觸發天數':>8} | "
          f"{'總損益':>13} | {'最大回撤':>13} | {'Calmar':>7} | {'勝率':>7} | "
          f"{'調整後Sharpe':>11}")
    print("-" * 104)
    for label, st in [("v7 原始（未回補）", s_raw), ("v7 轉倉價差回補", s_adj)]:
        print(f"{label:<26}| {st['n_events']:>8,} | {st['n_trades']:>8,} | "
              f"{st['n_days']:>8,} | {st['total_pnl']:>13,.0f} | "
              f"{st['max_drawdown']:>13,.0f} | {st['calmar']:>7.2f} | "
              f"{st['win_rate']:>7.2%} | {st['adj_sharpe']:>11.4f}")

    d_pnl = s_adj["total_pnl"] - s_raw["total_pnl"]
    print("\n" + "=" * 60)
    print("結論")
    print("=" * 60)
    print(f"  轉倉日 region 變化：新增 {len(added)}、移除 {len(removed)} 天")
    print(f"  交易筆數：{s_raw['n_trades']:,} → {s_adj['n_trades']:,}"
          f"（{s_adj['n_trades'] - s_raw['n_trades']:+,}）")
    print(f"  總損益：{s_raw['total_pnl']:,.0f} → {s_adj['total_pnl']:,.0f}"
          f"（{d_pnl:+,.0f}）")
    print(f"  Calmar：{s_raw['calmar']:.2f} → {s_adj['calmar']:.2f}")
    if len(added) + len(removed) == 0:
        print("  → 轉倉價差未改變任何訊號日，策略結果不受轉倉跳空影響（穩健）。")
    else:
        print("  → 轉倉價差改變了少數轉倉日訊號；影響幅度見上表，"
              "可據此判斷是否需在正式流程納入回補。")


if __name__ == "__main__":
    main()
