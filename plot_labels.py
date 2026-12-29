"""English display labels for charts.

Chart labels only: strategy code keeps its original (Chinese) keys and
values, and plotting functions pass those through ``en()`` right before
drawing, so no backtest logic or result depends on this module.
"""

import re

# Whole chart titles passed in by callers (matched exactly).
_TITLES = {
    "市值門檻 grid（三指數AND 開低走高×8%）":
        "Market-cap threshold grid (all three indices open lower, close higher × 8%)",
    "周轉率門檻 grid（三指數AND 開低走高×8%）":
        "Turnover threshold grid (all three indices open lower, close higher × 8%)",
    "停損 grid（三指數AND 開低走高×8%×小型×高周轉）":
        "Stop-loss grid (all three indices open lower, close higher × 8% × small cap × high turnover)",
    "強勢股門檻 grid（三指數AND 開低走高×小型×高周轉）":
        "Strong-stock gain threshold grid (all three indices open lower, close higher × small cap × high turnover)",
    "停損 grid v2（前日收盤基準，Gap 0%~4%）：Sharpe 左 / 總損益 右":
        "Stop-loss grid v2 (based on previous close, gap 0%–4%): Sharpe left / total P&L right",
    "Gap range grid（停損9%前日收盤基準）：Sharpe 左 / 總損益 右":
        "Gap range grid (9% stop based on previous close): Sharpe left / total P&L right",
}

# Exact phrases first (longest first is enforced in en()).
_PHRASES = {
    # intraday regions of an index
    "開高走高": "Open higher, close higher",
    "開高走低": "Open higher, close lower",
    "開低走高": "Open lower, close higher",
    "開低走低": "Open lower, close lower",
    # index ablation
    "台指期 TX": "TX futures",
    "加權指數 TAIEX": "TAIEX index",
    "櫃買指數 TPEx": "TPEx index",
    "不用指數": "No index filter",
    "只用 ": "Only ",
    # filter ablation
    "全部濾網": "All filters",
    "拿掉漲幅上限": "Drop gain cap",
    "拿掉市值": "Drop market cap",
    "拿掉周轉率": "Drop turnover",
    "拿掉Gap下限": "Drop gap floor",
    "只用漲幅濾網": "Gain filter only",
    "完全不設濾網": "No filters",
    # day-trading classes
    "可現股當沖賣": "Day-trade sell allowed",
    "暫停先賣後買": "Sell-first suspended",
    "可資券沖": "Margin/short day trade",
    # broker groups
    "個以上": "+ brokers",
    "個": " brokers",
    "低集中": "Low concentration",
    "中低": "Mid-low",
    "中高": "Mid-high",
    "高集中": "High concentration",
    # generic
    "不限": "No limit",
    "不設": "None",
    "下限": "Floor",
    "（基準）": " (baseline)",
    "(基準)": " (baseline)",
    "基準": "baseline",
    "總損益": "Total P&L",
    "交易筆數": "Trades",
    "上限係數": "Cap coefficient",
    "均量天數": "Avg-volume days",
    "基準金額": "Base amount",
}


def _yi(match: re.Match) -> str:
    """'200億' -> 'NT$20B', '5億' -> 'NT$0.5B' (1億 = NT$100M)."""
    v = float(match.group(1)) / 10
    s = f"{v:g}"
    return f"NT${s}B"


def en(text):
    """Translate a chart label to English; non-strings pass through."""
    if not isinstance(text, str):
        return text
    if text in _TITLES:
        return _TITLES[text]
    out = re.sub(r"(\d+(?:\.\d+)?)億", _yi, text)
    out = re.sub(r"(\d+)日", r"\1d", out)
    for zh in sorted(_PHRASES, key=len, reverse=True):
        out = out.replace(zh, _PHRASES[zh])
    out = re.sub(r"^(\d+)\.(?=[A-Za-z])", r"\1. ", out)
    out = re.sub(r"(?<=[A-Za-z])\(", " (", out)
    return out
