from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Iterable, List

import pandas as pd


def normalize_tickers(raw: str) -> List[str]:
    tokens = re.split(r"[,\n;]+", raw or "")
    cleaned = []
    for token in tokens:
        t = token.strip().upper()
        if t:
            cleaned.append(t)
    seen = set()
    out: List[str] = []
    for item in cleaned:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def safe_float(value, default: float | None = None) -> float | None:
    try:
        if value is None:
            return default
        if isinstance(value, str) and not value.strip():
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except Exception:
        return default


def clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return max(low, min(high, value))


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    abs_val = abs(value)
    if abs_val >= 1_000_000_000_000:
        return f"{value / 1_000_000_000_000:.{digits}f}T"
    if abs_val >= 1_000_000_000:
        return f"{value / 1_000_000_000:.{digits}f}B"
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.{digits}f}M"
    if abs_val >= 1_000:
        return f"{value / 1_000:.{digits}f}K"
    return f"{value:.{digits}f}"


def basis_points(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 10000:.0f} bps"


def asof_text() -> str:
    return datetime.now().strftime("%d %b %Y %H:%M")


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M")


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def compact_join(values: Iterable[str], sep: str = ", ") -> str:
    return sep.join([str(v) for v in values if v])


def cagr_from_series(series: pd.Series, years: int) -> float | None:
    if series is None or len(series.dropna()) < max(2, 252 * years // 2):
        return None
    clean = series.dropna()
    end = safe_float(clean.iloc[-1])
    start_index = -min(len(clean), 252 * years)
    start = safe_float(clean.iloc[start_index])
    if start is None or end is None or start <= 0:
        return None
    actual_years = abs(start_index) / 252.0
    if actual_years <= 0:
        return None
    return (end / start) ** (1 / actual_years) - 1


def stage_from_trend(price: float | None, sma_50: float | None, sma_200: float | None) -> str:
    if price is None or sma_50 is None or sma_200 is None:
        return "Unknown"
    if price > sma_50 > sma_200:
        return "Stage II"
    if price >= sma_200 and sma_50 <= sma_200:
        return "Stage I"
    if price < sma_50 < sma_200:
        return "Stage IV"
    return "Stage III"


def safe_ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b in (None, 0):
        return None
    return a / b


def to_records(df: pd.DataFrame | None) -> list[dict]:
    if df is None or df.empty:
        return []
    return df.fillna("").to_dict(orient="records")
