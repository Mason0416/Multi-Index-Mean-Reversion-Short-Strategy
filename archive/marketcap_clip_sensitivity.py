"""連續函數市值倉位：封頂/下限 clip 參數穩健性掃描。

倍數 = clip(市值/100億, 下限, 封頂)；每組 (封頂, 下限) 重新校準常數 k，
使平均下單金額 ≈ 97.5萬（報酬中性），再回測。看 Calmar 是否為穩健高原、
而非 2.0/0.3 的 gridsearch 巧合。其餘沿用 v6 基礎條件。

掃描：封頂 {1.5,1.75,2.0,2.25,2.5} × 下限 {0.2,0.3,0.4,0.5} = 20 組。
輸出：對比表 + output/marketcap_clip_sensitivity.png（X=封頂、各下限一線）。

執行：python marketcap_clip_sensitivity.py（cache-only）
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import full_grid_search as fg
import index_region_backtest as irb
import main_final as mf
from index_ablation import combo_stats
from marketcap_continuous_sizing import build_prep

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"
MV_REF = 100e8
TARGET_AMOUNT = 975_000
CAPS = [1.5, 1.75, 2.0, 2.25, 2.5]
FLOORS = [0.2, 0.3, 0.4, 0.5]


def _amounts(prep: pd.DataFrame, k: float, cap: float,
             floor: float) -> np.ndarray:
    mult = np.clip(prep["market_value"].to_numpy() / MV_REF, floor, cap)
    return np.minimum(mf.POSITION_BASE * mult * k, prep["liq_cap"].to_numpy())


def _calibrate(prep: pd.DataFrame, cap: float, floor: float) -> float:
    lo, hi = 0.3, 8.0
    for _ in range(60):
        k = (lo + hi) / 2
        if _amounts(prep, k, cap, floor).mean() < TARGET_AMOUNT:
            lo = k
        else:
            hi = k
    return (lo + hi) / 2


def _backtest(prep: pd.DataFrame, k: float, cap: float, floor: float,
              total_days: int) -> dict:
    amount = _amounts(prep, k, cap, floor)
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
    return combo_stats(trades.sort_values(["date", "stock_id"]), total_days)


def plot_sensitivity(df: pd.DataFrame, out_path: str) -> None:
    """X=封頂、每個下限一條線、Y=Calmar；標出 2.0/0.3 與合理範圍帶。"""
    fig, ax = plt.subplots(figsize=(11, 6))
    for floor in FLOORS:
        sub = df[df["下限"] == floor].sort_values("封頂")
        lw = 2.6 if floor == 0.3 else 1.4
        ax.plot(sub["封頂"], sub["Calmar"], marker="o", linewidth=lw,
                label=f"Floor {floor}" + (" (baseline)" if floor == 0.3 else ""))
    ax.axvspan(1.75, 2.25, color="orange", alpha=0.10,
               label="Reasonable range (cap 1.75–2.25)")
    ax.axhline(8.0, color="gray", linestyle="--", linewidth=1,
               label="Calmar = 8")
    base = df[(df["封頂"] == 2.0) & (df["下限"] == 0.3)]
    if not base.empty:
        ax.scatter([2.0], [base["Calmar"].iloc[0]], color="red", s=70,
                   zorder=5, label="Current 2.0/0.3")
    ax.set_xlabel("Cap value")
    ax.set_ylabel("Calmar")
    ax.set_title("Continuous market-cap sizing: robustness of clip parameters (each set return-neutral calibrated)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def main() -> None:
    """主流程：建 prep → 20 組掃描 → 表 + 圖 + 判斷。"""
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
    print(f"v6 交易：{len(v6)} 筆")
    prep = build_prep(v6, data)

    rows = []
    print("\n" + "=" * 78)
    print("clip 參數掃描（每組已校準 k 使平均下單金額 ≈ 97.5萬）")
    print("=" * 78)
    print(f"{'封頂':>5} | {'下限':>5} | {'校準k':>7} | {'總損益':>13} | "
          f"{'最大回撤':>13} | {'Calmar':>7} | {'調整後Sharpe':>11}")
    print("-" * 78)
    for floor in FLOORS:
        for cap in CAPS:
            k = _calibrate(prep, cap, floor)
            s = _backtest(prep, k, cap, floor, total_days)
            rows.append({"封頂": cap, "下限": floor, "k": k,
                         "total_pnl": s["total_pnl"],
                         "max_drawdown": s["max_drawdown"],
                         "Calmar": s["calmar"], "adj_sharpe": s["adj_sharpe"]})
            print(f"{cap:>5} | {floor:>5} | {k:>7.3f} | {s['total_pnl']:>13,.0f}"
                  f" | {s['max_drawdown']:>13,.0f} | {s['calmar']:>7.2f} | "
                  f"{s['adj_sharpe']:>11.4f}")
    df = pd.DataFrame(rows)

    plot_sensitivity(df, os.path.join(OUTPUT_DIR,
                                      "marketcap_clip_sensitivity.png"))

    # 判斷：合理範圍（封頂1.75~2.25、下限0.2~0.4）Calmar 是否穩定 ≥ 8
    core = df[(df["封頂"].between(1.75, 2.25)) & (df["下限"].between(0.2, 0.4))]
    print("\n" + "=" * 60)
    print("判斷（合理範圍：封頂1.75~2.25、下限0.2~0.4，共 %d 組）" % len(core))
    print("=" * 60)
    print(f"  Calmar：min={core['Calmar'].min():.2f}, "
          f"max={core['Calmar'].max():.2f}, "
          f"全域 min={df['Calmar'].min():.2f}, max={df['Calmar'].max():.2f}")
    if core["Calmar"].min() >= 8.0:
        print("  → 合理範圍內 Calmar 全數 ≥ 8、無劇烈跳動 → 穩健高原，"
              "非 gridsearch 巧合；2.0/0.3 落在平頂上，可安心採用。")
    else:
        span = core["Calmar"].max() - core["Calmar"].min()
        print(f"  → 合理範圍內 Calmar 最低 {core['Calmar'].min():.2f}"
              f"（跨度 {span:.2f}）；需檢視是否對 clip 參數過度敏感。")


if __name__ == "__main__":
    main()
