# archive/ — 已放棄／實驗性檔案

這個資料夾收納開發過程中的實驗、驗證與除錯腳本。它們**不屬於主程式**，
保留下來只為了記錄探索過程與結論。主程式（`main.py` 等）不依賴這裡的任何檔案。

## 主程式（保留在專案根目錄）

- `main.py`：主流程（全市場漲停股放空、TX region 維度回測）
- `index_region_backtest.py`：指數 region → 強勢股隔日放空（多門檻掃描，目前主力研究）
- `portfolio_backtest.py`：`PortfolioBacktester`（投資組合回測引擎）
- `data_loader.py`：資料載入（FinMind + 本地 CSV 快取）
- `market_scanner.py`：漲停／強勢股事件偵測與當沖可放空過濾
- `strategy.py`：region 分類與訊號建立

## 封存檔案與放棄原因

| 檔案 | 是什麼 | 為什麼放棄 |
|------|--------|-----------|
| `test_pipeline.py` | 150 檔抽樣的流程驗證腳本 | 已被全市場版（`main.py`）取代 |
| `test_intraday.py` | 分鐘線（TaiwanStockKBar）可行性測試 | API 一次只回單日單股、呼叫次數過多，改用日線 `high` 替代 |
| `test_minute.py` | 分鐘線資料量／漲停觸及測試 | 同上：分鐘級全市場成本不可行，改用日線 `high` 替代 |
| `test_event_minute.py` | 事件日分鐘線測試 | 同上：分鐘級路線放棄 |
| `diagnose_region.py` | TX region 除錯腳本 | 用來確認「開高走低=0」是市場結構現象、非 bug，任務已完成 |
| `insample_outsample.py` | 開低走低的 IS/OOS 切分 | 樣本只來自 4–5 天，統計意義不足 |
| `cross_signal.py` | TX region × S&P500 regime 交叉 | 事件過度碎片化，Sharpe 皆為單日群聚的假象 |
| `sp500_signal.py` | S&P500 同步／逆勢濾網 | 後續整合進 `market_scanner.py`（此獨立版封存） |
| `yearly_split_kgzd.py` | 開高走低事件三種定義的逐年績效拆解 | 一次性分析腳本，依賴 `diagnose_region.py`，任務完成後封存 |
| `backtest.py` | `DayTradingBacktester`（單股票當沖回測引擎） | 已被 `portfolio_backtest.py`（投資組合版）取代 |
| `signals.py` | 早期單股訊號產生範本（generate_signals_matrix） | 已被 `strategy.py` / `index_region_backtest.py` 的 region 訊號取代 |
| `test_index_data.py` | 指數資料源（TAIEX/TPEx）可用性與跳空統計探測 | 一次性探測腳本，結論已併入 `index_region_backtest.py` |
| `test_broker.py` | 分點籌碼資料（TradingDailyReport）可用性與欄位探測 | 一次性資料可行性測試，結論已併入 `broker_analysis.py` |
| `test_size_turnover.py` | 市值／周轉率資料（MarketValue、成交量）可用性與計算驗證 | 一次性資料可行性測試，結論已併入 `index_region_backtest.py` 濾網 |
| `test_tpex_intraday.py` | 櫃買 5 秒盤中指數（`TaiwanStockEvery5SecondsIndex` / `TPExIndex`）存在性、欄位與歷史覆蓋探測 | 一次性資料可行性測試，結論已併入 `tpex_timing_analysis.py` |
| `atr_position_sizing.py` / `atr_reverse_position_sizing.py` | ATR波動度倉位（正向/反向）：測試證明兩個方向皆劣於v6等權方案，已放棄 | 波動度非有用倉位訊號；v6 固定金額+流動性上限為最優，故不採用 |
| `marketcap_position_sizing.py` | 市值三段式分級倉位（大/中/小市值不同係數，grid search） | 市值分級路線起點；雖回測 Calmar 高於等權，但整條路線經 review 後未採用（見下） |
| `marketcap_neutral_sizing.py` | 報酬中性版市值分級（校準平均下單金額對齊 v6 後再比較） | 同上，市值分級路線的中間探索版本 |
| `marketcap_coef_grid.py` | 市值三段式係數 grid search（B/C/D/E/F 版） | 同上，用於搜三段式最佳係數（C 版 Calmar 7.86） |
| `marketcap_continuous_sizing.py` | 市值連續函數倉位（下單金額 ∝ 市值、封頂2/下限0.3、k=1.536 校準） | 市值路線最終形態（Calmar 8.91）；**校準常數依歷史反推、非市場機制推導**，經 review 後未採用 |
| `marketcap_clip_sensitivity.py` | 連續函數封頂/下限 clip 參數 20 組穩健性掃描 | 佐證上者非 clip 過擬合；隨市值路線一併封存 |

> **市值分級倉位（上列 5 支）放棄原因：** 連續函數版雖在回測中 Calmar 最高（8.91
> vs v6 等權 6.93），但其報酬中性校準常數（k=1.536）係由「v6 歷史平均下單金額」
> 反推而得，屬對歷史資料的擬合、非由市場機制推導，**經學長 review 後認為公式邏輯性
> 不足**，整條市值分級路線予以放棄，倉位退回 v6 等權（固定金額 + 流動性上限）。
> 探索過程仍記錄於 `CHANGELOG.md`（v6→v7 節）與 `README.md` §3.18 供參考。
> 註：這 5 支腳本原依賴根目錄的 `main_final.py` / `full_grid_search.py` 等模組，
> 封存後若要重跑需置回根目錄或調整 import 路徑。

> 上述 `test_*.py` 皆為**資料可行性測試腳本**：確認 FinMind 資料集存在性、
> 欄位格式、覆蓋範圍後即完成階段性任務，不再需要重複執行，故封存於此。
>
> 註：`test_pipeline.py` 與 `test_event_minute.py` 在封存時已不存在於專案中，
> 僅在此處留存說明備查。
