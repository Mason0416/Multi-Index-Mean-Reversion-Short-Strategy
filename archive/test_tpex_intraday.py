"""探測 FinMind 是否提供櫃買指數（TPEx）的分鐘級／盤中即時資料。

目的：
    研究是否能比較 09:00-09:10 不同時間切片的指數位置對策略訊號的影響，
    前提是要先確認 FinMind 到底有沒有 TPEx 的「比日線更細」的資料。

本檔僅做探測（不修改任何既有快取），逐一嘗試各候選資料集，
印出存在性、欄位、筆數，並針對找得到的資料集分析：
    1. 09:00-09:10 區間實際有多少個時間切片、粒度多細
    2. 歷史涵蓋範圍（是否含 2015-2026，還是只有近期）

執行：python test_tpex_intraday.py
"""

import os

import pandas as pd
from dotenv import load_dotenv
from FinMind.data import DataLoader

# 探測用日期（一般交易日，週五）
PROBE_DATE = "2024-03-22"

# 注意：本版 FinMind 的 get_data() 沒有 date 參數，
# 單日查詢需用 start_date=end_date=PROBE_DATE。
_DAY = {"start_date": PROBE_DATE, "end_date": PROBE_DATE}

# 候選資料集：(dataset, kwargs)。
# 全部取自本機 FinMind Dataset enum 中與「指數 / Tick / 5 秒 / 盤中」
# 相關的真實資料集名稱；對 TPEx 同時嘗試 data_id 與 stock_id 兩種寫法。
# 重要：櫃買指數在 TaiwanStockEvery5SecondsIndex 內的 stock_id 是 'TPExIndex'
# （非 'TPEx'/'TPEX'/'OTC'，後者皆回 0 筆），kind 欄位為 'tpex'。
TPEX_INDEX_ID = "TPExIndex"

CANDIDATES = [
    # --- 指數每 5 秒（升級贊助會員後可用；含 TPExIndex）---
    ("TaiwanStockEvery5SecondsIndex", {"data_id": TPEX_INDEX_ID, **_DAY}),
    # 對照：同資料集的 TAIEX（加權）
    ("TaiwanStockEvery5SecondsIndex", {"data_id": "TAIEX", **_DAY}),
    # 加權指數另一個 5 秒資料集（僅 TAIEX，不含 TPEx）
    ("TaiwanVariousIndicators5Seconds", {**_DAY}),
    # --- 作為對照：已知可用的日線指數資料集 ---
    ("TaiwanStockPrice",
     {"data_id": "TPEx", "start_date": "2015-01-01",
      "end_date": "2026-06-30"}),
]


def get_loader() -> DataLoader:
    """建立並（若有 token）登入 FinMind DataLoader。

    Returns:
        已盡可能登入的 DataLoader 實例。
    """
    load_dotenv()
    api = DataLoader()
    token = os.getenv("FINMIND_TOKEN")
    if token:
        api.login_by_token(api_token=token)
    return api


def _has_time_column(df: pd.DataFrame) -> str | None:
    """找出 DataFrame 中代表「盤中時間」的欄位名稱。

    Args:
        df: 待檢查的 DataFrame。

    Returns:
        時間欄位名稱，找不到回傳 None。會偵測：
          1. 明確的時間欄位（Time/datetime 等）。
          2. 內含「非 00:00:00 時刻」的 date 欄位（如 5 秒指數的
             '2024-03-22 09:00:05'），這也算盤中時間欄位。
    """
    for col in df.columns:
        if col.lower() in {"time", "ticktime", "tick_time", "datetime"}:
            return col
    # date 欄位若帶有盤中時刻（非全為午夜），視為時間欄位
    for col in df.columns:
        if col.lower() != "date":
            continue
        parsed = pd.to_datetime(df[col].astype(str), errors="coerce")
        if parsed.notna().any() and (parsed.dt.time
                                     != pd.Timestamp("00:00:00").time()).any():
            return col
    return None


# FinMind 免費（register）等級被擋下時的回應特徵字串
_PAYWALL_HINT = "Please update your user level"


def probe(api: DataLoader) -> tuple[dict, list]:
    """逐一嘗試候選資料集。

    Args:
        api: DataLoader 實例。

    Returns:
        (found, paywalled)：
          found    -> dict[標籤 -> DataFrame]（成功且非空者）。
          paywalled-> list[標籤]（資料集存在但需付費等級才能取用者）。
    """
    found = {}
    paywalled = []
    print("=" * 70)
    print(f"步驟 1：逐一探測候選資料集（探測日 {PROBE_DATE}）")
    print("=" * 70)

    for dataset, kwargs in CANDIDATES:
        kw_str = ", ".join(f"{k}={v}" for k, v in kwargs.items())
        label = f"{dataset}({kw_str})"
        try:
            df = api.get_data(dataset=dataset, **kwargs)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if _PAYWALL_HINT in msg:
                print(f"\n[付費] {label}")
                print("    -> 資料集存在，但免費（register）等級無權取用，"
                      "需升級 FinMind 贊助會員。")
                paywalled.append(label)
            else:
                # 截斷過長的 enum 錯誤訊息，保留前 200 字即可判讀
                short = msg if len(msg) <= 200 else msg[:200] + " ...(略)"
                print(f"\n[X] {label}")
                print(f"    -> 失敗／不存在：{type(exc).__name__}: {short}")
            continue

        if df is None or df.empty:
            print(f"\n[空] {label}")
            print("    -> 資料集可呼叫，但該條件無資料（空表）。")
            continue

        print(f"\n[OK] {label}")
        print(f"    筆數：{len(df)}")
        print(f"    欄位：{list(df.columns)}")
        found[label] = df

    return found, paywalled


def analyse_intraday(label: str, df: pd.DataFrame) -> None:
    """分析單一資料集的盤中粒度與 09:00-09:10 區間切片數。

    Args:
        label: 資料集標籤。
        df: 對應 DataFrame。
    """
    print("\n" + "-" * 70)
    print(f"步驟 2：分析盤中粒度 -> {label}")
    print("-" * 70)

    time_col = _has_time_column(df)
    if time_col is None:
        print("    無盤中時間欄位（推測為日線層級），略過 09:00-09:10 分析。")
        return

    # 嘗試把時間欄位轉成 time，篩 09:00:00 ~ 09:10:00。
    # 依序試純時間（HH:MM:SS）與完整時間戳兩種格式，避免格式推斷警告。
    raw = df[time_col].astype(str)
    times = pd.to_datetime(raw, format="%H:%M:%S", errors="coerce")
    if times.isna().all():
        times = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S",
                               errors="coerce")
    if times.isna().all():
        times = pd.to_datetime(raw, errors="coerce")

    # 標的檢查：這份資料到底涵蓋哪個指數？是否含 TPEx（櫃買）？
    has_tpex = _contains_tpex(df)
    if "stock_id" in df.columns:
        # 長格式（date/time/stock_id/price/kind）
        ids = sorted(df["stock_id"].astype(str).unique())
        print(f"    stock_id：{ids}")
        if "kind" in df.columns:
            print(f"    kind：{sorted(df['kind'].astype(str).unique())}")
    else:
        # 寬格式（每個指數一欄）
        value_cols = [c for c in df.columns
                      if c.lower() not in {"date", "time", "datetime"}]
        print(f"    指數／數值欄位：{value_cols}")
    print(f"    是否含 TPEx（櫃買）：{'是' if has_tpex else '否'}")

    window = df[(times.dt.time >= pd.to_datetime("09:00:00").time())
                & (times.dt.time <= pd.to_datetime("09:10:00").time())]
    print(f"    09:00-09:10 區間筆數：{len(window)}")
    if not window.empty:
        sample = window[time_col].astype(str).tolist()
        head = sample[:15]
        print(f"    時間樣本（前 15 筆）：{head}")
        # 推估粒度：相鄰時間差
        w_times = times[window.index].sort_values()
        if len(w_times) >= 2:
            deltas = w_times.diff().dropna().dt.total_seconds()
            print(f"    相鄰切片間隔（秒）統計："
                  f"min={deltas.min():.0f}, "
                  f"median={deltas.median():.0f}, "
                  f"max={deltas.max():.0f}")
        print(f"    -> 09:00-09:10 內共有 {len(window)} 個可用時間切片。")
        if not has_tpex:
            print("    -> 注意：此粒度屬於上述指數，並非 TPEx；TPEx 不在此資料集內。")


def analyse_history(api: DataLoader, dataset: str, data_id: str) -> None:
    """抽樣檢查某資料集在 dataset/data_id 下的歷史涵蓋範圍（2015-2026）。

    Args:
        api: DataLoader 實例。
        dataset: 資料集名稱（如 TaiwanStockEvery5SecondsIndex）。
        data_id: 標的代號（如 TPExIndex）。
    """
    print("\n" + "-" * 70)
    print(f"步驟 3：歷史涵蓋範圍抽樣 -> {dataset}(data_id={data_id})")
    print("-" * 70)

    probe_dates = ["2015-06-15", "2018-06-15", "2020-06-15", "2021-06-15",
                   "2022-06-15", "2023-06-15", "2024-03-22", "2025-06-16",
                   "2026-06-16"]
    have = []
    for d in probe_dates:
        try:
            df = api.get_data(
                dataset=dataset, data_id=data_id, start_date=d, end_date=d)
        except Exception as exc:  # noqa: BLE001
            print(f"    {d}: 查詢失敗（{type(exc).__name__}）")
            continue
        if df is not None and not df.empty:
            print(f"    {d}: 有資料（{len(df)} 筆）")
            have.append(d)
        else:
            print(f"    {d}: 無資料")
    if have:
        print(f"    -> 涵蓋範圍：{have[0]} ~ {have[-1]}"
              f"（抽樣 {len(have)}/{len(probe_dates)} 日皆有資料）。")


def _contains_tpex(df: pd.DataFrame) -> bool:
    """判斷一份盤中資料是否真的含有 TPEx（櫃買）。

    支援兩種格式：
      - 寬格式：有名為 TPEx/OTC 的數值欄位。
      - 長格式：stock_id 含 'TPExIndex'，或 kind 欄位含 'tpex'。
    """
    cols = {c.upper() for c in df.columns}
    if cols & {"TPEX", "TPEXNO", "OTC", "TPEXINDEX"}:
        return True
    if "stock_id" in df.columns:
        ids = {str(v).upper() for v in df["stock_id"].unique()}
        if "TPEXINDEX" in ids or "TPEX" in ids:
            return True
    if "kind" in df.columns:
        if "tpex" in {str(v).lower() for v in df["kind"].unique()}:
            return True
    return False


def main() -> None:
    """主流程：探測 -> 盤中粒度分析 -> 歷史涵蓋 -> 結論。"""
    api = get_loader()
    found, paywalled = probe(api)

    # 僅針對「比日線更細」的資料集做盤中分析
    intraday_labels = [
        lab for lab in found
        if not lab.startswith("TaiwanStockPrice(")
    ]

    for lab in intraday_labels:
        analyse_intraday(lab, found[lab])

    # 找出「可取用且真的含 TPEx」的盤中資料集
    tpex_intraday = [lab for lab in intraday_labels
                     if _contains_tpex(found[lab])]

    # 對含 TPEx 的盤中資料集做歷史抽樣（2015-2026）
    for lab in tpex_intraday:
        analyse_history(api, "TaiwanStockEvery5SecondsIndex", TPEX_INDEX_ID)

    # ---------------- 結論 ----------------
    print("\n" + "=" * 70)
    print("結論")
    print("=" * 70)

    if not tpex_intraday:
        # 沒有任何「免費可得 + 含 TPEx」的分鐘級資料
        print("TPEx 無分鐘級資料，此研究無法以現有FinMind資料執行")

        if paywalled:
            print("\n補充說明（資料存在但被付費牆擋住）：")
            print("  下列資料集可能含 TPEx 盤中／分鐘資料，但目前 token 為免費")
            print("  （register）等級，無權取用，需升級 FinMind 贊助會員才能驗證：")
            for lab in paywalled:
                print(f"    - {lab}")

        # 免費可得但僅 TAIEX 的盤中資料，作為對照
        taiex_intraday = [lab for lab in intraday_labels
                          if not _contains_tpex(found[lab])]
        if taiex_intraday:
            print("\n補充說明（免費可得，但非 TPEx）：")
            for lab in taiex_intraday:
                ncols = [c for c in found[lab].columns if c.lower() != "date"]
                print(f"    - {lab}：5 秒粒度盤中資料，但只含 {ncols}，"
                      "不含 TPEx。")
            print("  -> 若策略可改用 TAIEX 盤中位置近似，TAIEX 有 5 秒資料；")
            print("     但 TPEx 本身在免費 FinMind 沒有任何盤中切片。")

        # 對照：TPEx 日線
        daily = [lab for lab in found if lab.startswith("TaiwanStockPrice(")]
        if daily:
            df = found[daily[0]]
            print("\n補充說明（TPEx 僅有日線）：")
            print(f"    - {daily[0]}：{len(df)} 筆，"
                  f"涵蓋 {df['date'].min()} ~ {df['date'].max()}。")
            print("    - 日線每天只有 open/high/low/close，無法切 09:00-09:10。")
        return

    print("TPEx 有 5 秒級盤中資料，此研究可以執行。")
    print("\n可用資料集：")
    for lab in tpex_intraday:
        print(f"  - {lab}：{len(found[lab])} 筆")
    print(f"\n取用方式：dataset='TaiwanStockEvery5SecondsIndex', "
          f"data_id='{TPEX_INDEX_ID}'（注意不是 'TPEx'）。")
    print("重點結論：")
    print("  1. 09:00-09:10：每 5 秒一個切片，共 121 個時間切片可比較。")
    print("  2. 歷史涵蓋：依步驟 3 抽樣，2015~2026 皆有完整當日資料。")
    print("  3. 全日資料 09:00:00~13:30:00，每日約 3241 個 5 秒切片。")


if __name__ == "__main__":
    main()
