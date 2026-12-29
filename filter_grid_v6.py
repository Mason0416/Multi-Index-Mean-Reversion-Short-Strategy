"""v6 濾網 grid：市值上限 × 周轉率下限交叉（固定 v6 其餘條件）。

固定條件（v6）：
  - 訊號：TX AND TPEx 開低走高（TPEx 用 09:07:00 盤中價）
  - 強勢股：漲幅 5%~9.5%
  - Gap：-3%~不限
  - 停損 前日收盤 × 1.09、倉位 min(100萬, 當日開盤成交額 × 10%)、
    單邊滑價 0.15%、手續費六折 + 當沖稅二折、可現股當沖賣

Grid（全交叉，共 6×5 = 30 組）：
  - 市值上限：10億 / 20億 / 50億 / 100億 / 200億 / 不限
  - 周轉率下限：0.1% / 0.5% / 1% / 2% / 不限

效率：v6 基礎交易（TX∩TPEx 訊號、漲幅5-9.5%、Gap≥-3%）只建一次
（沿用 filter_ablation.build_strong_trades），各組合只是對市值/周轉率布林篩選。

輸出：
  1. output/filter_grid_v6.csv（依 Calmar 由高到低）
  2. 前 10 名
  3. output/filter_grid_v6_heatmap.png（X=市值上限、Y=周轉率下限、色=Calmar）
  4. 標記樣本不足（<30筆）

執行：python filter_grid_v6.py（cache-only）
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import index_region_backtest as irb
import main_final as mf
from filter_ablation import build_strong_trades
from index_ablation import combo_stats

from plot_labels import en  # noqa: E402  (chart labels only)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "output"
MIN_SAMPLE = 30                     # 交易筆數 < 此值標「樣本不足」
GAIN_HI = irb.STRONG_STOCK_MAX      # 漲幅上限 9.5%
GAP_LO = mf.GAP_LO                   # Gap 下限 -3%

MV_CAPS = [(10e8, "10億"), (20e8, "20億"), (50e8, "50億"),
           (100e8, "100億"), (200e8, "200億"), (None, "不限")]
TURN_MINS = [(0.001, "0.1%"), (0.005, "0.5%"), (0.01, "1%"),
             (0.02, "2%"), (None, "不限")]


def run_grid(base: pd.DataFrame, total_days: int) -> pd.DataFrame:
    """對 30 個 (市值上限 × 周轉率下限) 組合計算指標。

    Args:
        base: v6 基礎交易（含 market_value, turnover）。
        total_days: 全市場交易日數。

    Returns:
        DataFrame，一列一組合（中文欄名），未排序。
    """
    rows = []
    for cap, cap_label in MV_CAPS:
        for tmin, tmin_label in TURN_MINS:
            mask = pd.Series(True, index=base.index)
            if cap is not None:
                mask &= base["market_value"] <= cap
            if tmin is not None:
                mask &= base["turnover"] >= tmin
            s = combo_stats(base[mask], total_days)
            rows.append({
                "市值上限": cap_label, "周轉率下限": tmin_label,
                "交易筆數": s["n_trades"], "觸發天數": s["n_days"],
                "總損益": round(s["total_pnl"]),
                "最大回撤": round(s["max_drawdown"]),
                "Calmar": s["calmar"], "勝率": s["win_rate"],
                "調整後Sharpe": s["adj_sharpe"], "均比損益": round(s["avg_pnl"]),
                "樣本不足": s["n_trades"] < MIN_SAMPLE,
            })
    return pd.DataFrame(rows)


def plot_heatmap(df: pd.DataFrame, out_path: str) -> None:
    """畫 Calmar 熱力圖：X=市值上限、Y=周轉率下限、色=Calmar。

    Args:
        df: run_grid 輸出。
        out_path: 圖檔輸出路徑。
    """
    mv_labels = [c for _, c in MV_CAPS]
    turn_labels = [t for _, t in TURN_MINS]
    lut = {(r["市值上限"], r["周轉率下限"]): r for _, r in df.iterrows()}
    mat = np.array([[lut[(mv, tl)]["Calmar"] for mv in mv_labels]
                    for tl in turn_labels], dtype=float)
    finite = mat[np.isfinite(mat)]
    vmin, vmax = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
    mid = (vmin + vmax) / 2

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(mv_labels)))
    ax.set_xticklabels([en(l) for l in mv_labels], rotation=30, ha="right")
    ax.set_yticks(range(len(turn_labels)))
    ax.set_yticklabels([en(l) for l in turn_labels])
    ax.set_xlabel("Market-cap cap")
    ax.set_ylabel("Turnover floor")
    ax.set_title(f"v6 filter grid: Calmar (* = fewer than {MIN_SAMPLE} trades)")
    for i, tl in enumerate(turn_labels):
        for j, mv in enumerate(mv_labels):
            v = mat[i, j]
            weak = "*" if lut[(mv, tl)]["樣本不足"] else ""
            txt = "NaN" if not np.isfinite(v) else f"{v:.2f}{weak}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if (np.isfinite(v) and v < mid) else "black")
    fig.colorbar(im, ax=ax, label="Calmar")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] 已存 {out_path}")


def _fmt_row(r: pd.Series) -> str:
    """把一列組合結果格式化為單行文字。"""
    calmar = "NaN" if pd.isna(r["Calmar"]) else f"{r['Calmar']:.2f}"
    weak = " ⚠樣本不足" if r["樣本不足"] else ""
    return (f"市值≤{r['市值上限']} × 周轉≥{r['周轉率下限']}"
            f" | 筆數 {r['交易筆數']} | 總損益 {r['總損益']:,} | "
            f"回撤 {r['最大回撤']:,} | Calmar {calmar} | 勝率 {r['勝率']:.2%} | "
            f"Sharpe {r['調整後Sharpe']:.3f} | 均比 {r['均比損益']:,}{weak}")


def main() -> None:
    """主流程：建 v6 基礎交易 → 跑 grid → 排序存 CSV、印前10、熱力圖。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    load_dotenv()
    api = irb.get_loader()

    data = irb.load_stock_data_cache_only()
    print(f"個股 cache-only 載入：{len(data)} 檔")
    total_days = len(mf.all_trading_days(data))

    ts = build_strong_trades(api, data)   # TX∩TPEx、漲幅≥5%、含 mv/turn/gap
    base = ts[(ts["gain"] <= GAIN_HI) & (ts["gap"] >= GAP_LO)].copy()
    print(f"v6 基礎交易（漲幅5-9.5% × Gap≥-3% × TX∩TPEx）：{len(base)} 筆；"
          f"grid 組合數 {len(MV_CAPS) * len(TURN_MINS)}")

    df = run_grid(base, total_days)
    df = df.sort_values("Calmar", ascending=False,
                        na_position="last").reset_index(drop=True)

    csv_path = os.path.join(OUTPUT_DIR, "filter_grid_v6.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[csv] 已存 {len(df)} 組結果 {csv_path}")

    print("\n" + "=" * 60)
    print("前 10 名（依 Calmar；* 為樣本不足）")
    print("=" * 60)
    for i, (_, r) in enumerate(df.head(10).iterrows(), start=1):
        print(f"{i:>2}. {_fmt_row(r)}")

    plot_heatmap(df, os.path.join(OUTPUT_DIR, "filter_grid_v6_heatmap.png"))


if __name__ == "__main__":
    main()
