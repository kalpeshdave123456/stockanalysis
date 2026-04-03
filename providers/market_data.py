from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yfinance as yf

from core.config import DEFAULT_LOOKBACK_PERIOD
from core.utils import cagr_from_series, safe_float, safe_ratio, stage_from_trend


@dataclass
class StockSnapshot:
    ticker: str
    info: Dict[str, Any]
    price_history: pd.DataFrame
    metrics: Dict[str, Any]
    news: List[Dict[str, Any]]
    errors: List[str]


def _find_row(df: pd.DataFrame | None, labels: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    lowered = {str(idx).strip().lower(): idx for idx in df.index}
    for label in labels:
        idx = lowered.get(label.lower())
        if idx is not None:
            series = df.loc[idx]
            return pd.to_numeric(series, errors="coerce")
    return None


def _last_value(series: pd.Series | None) -> float | None:
    if series is None:
        return None
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    return safe_float(s.iloc[0])


def _prev_value(series: pd.Series | None, idx: int = 1) -> float | None:
    if series is None:
        return None
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) <= idx:
        return None
    return safe_float(s.iloc[idx])


def _calc_cagr(series: pd.Series | None, periods_back: int = 3) -> float | None:
    if series is None:
        return None
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) <= periods_back:
        return None
    current = safe_float(s.iloc[0])
    past = safe_float(s.iloc[periods_back])
    if current is None or past is None or current <= 0 or past <= 0:
        return None
    years = periods_back
    return (current / past) ** (1 / years) - 1


def _calc_rsi(close: pd.Series, period: int = 14) -> float | None:
    if close is None or len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return safe_float(rsi.iloc[-1])


def _history_metrics(hist: pd.DataFrame) -> Dict[str, Any]:
    if hist is None or hist.empty:
        return {}
    close = hist["Close"].dropna()
    latest = safe_float(close.iloc[-1])
    sma_50 = safe_float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma_200 = safe_float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
    high_52w = safe_float(close.tail(252).max()) if len(close) >= 20 else safe_float(close.max())
    low_52w = safe_float(close.tail(252).min()) if len(close) >= 20 else safe_float(close.min())
    returns_1y = safe_float((close.iloc[-1] / close.iloc[-252] - 1) if len(close) >= 252 else None)
    returns_3y = cagr_from_series(close, 3)
    returns_5y = cagr_from_series(close, 5)
    returns_10y = cagr_from_series(close, 10)
    vol_1y = safe_float(close.pct_change().tail(252).std() * np.sqrt(252)) if len(close) >= 60 else None
    rsi_14 = _calc_rsi(close, 14)
    stage = stage_from_trend(latest, sma_50, sma_200)
    pct_vs_200dma = safe_ratio((latest - sma_200) if latest is not None and sma_200 is not None else None, sma_200)

    return {
        "price": latest,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "return_1y": returns_1y,
        "cagr_3y_price": returns_3y,
        "cagr_5y_price": returns_5y,
        "cagr_10y_price": returns_10y,
        "volatility_1y": vol_1y,
        "rsi_14": rsi_14,
        "weinstein_stage": stage,
        "pct_vs_200dma": pct_vs_200dma,
    }


def _fundamental_metrics(info: Dict[str, Any], income_stmt: pd.DataFrame | None, cashflow: pd.DataFrame | None, balance_sheet: pd.DataFrame | None) -> Dict[str, Any]:
    revenue_series = _find_row(income_stmt, ["Total Revenue", "Operating Revenue", "Revenue"])
    ebit_series = _find_row(income_stmt, ["EBIT", "Operating Income", "Operating Revenue", "Pretax Income"])
    net_income_series = _find_row(income_stmt, ["Net Income", "Net Income Common Stockholders", "Net Income Including Noncontrolling Interests"])
    interest_series = _find_row(income_stmt, ["Interest Expense", "Net Interest Income", "Interest Expense Non Operating"])
    ocf_series = _find_row(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Cash Flow From Operations"])
    capex_series = _find_row(cashflow, ["Capital Expenditure", "Capital Expenditures"])
    fcf_series = _find_row(cashflow, ["Free Cash Flow"])
    debt_series = _find_row(balance_sheet, ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"])
    cash_series = _find_row(balance_sheet, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Cash"])
    equity_series = _find_row(balance_sheet, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"])

    revenue_latest = _last_value(revenue_series)
    revenue_prev = _prev_value(revenue_series)
    revenue_cagr_3y = _calc_cagr(revenue_series, 3)
    net_income = _last_value(net_income_series)
    operating_cash_flow = _last_value(ocf_series) or safe_float(info.get("operatingCashflow"))
    capex = _last_value(capex_series)
    free_cash_flow = _last_value(fcf_series) or safe_float(info.get("freeCashflow"))
    total_debt = _last_value(debt_series) or safe_float(info.get("totalDebt"))
    cash = _last_value(cash_series) or safe_float(info.get("totalCash"))
    equity = _last_value(equity_series)
    ebit = _last_value(ebit_series)
    interest_expense = abs(_last_value(interest_series) or 0) or None

    pe = safe_float(info.get("trailingPE") or info.get("forwardPE"))
    pb = safe_float(info.get("priceToBook"))
    roe = safe_float(info.get("returnOnEquity"))
    roa = safe_float(info.get("returnOnAssets"))
    debt_to_equity = safe_float(info.get("debtToEquity"))
    market_cap = safe_float(info.get("marketCap"))
    enterprise_value = safe_float(info.get("enterpriseValue"))
    insider_pct = safe_float(info.get("heldPercentInsiders"))
    institutional_pct = safe_float(info.get("heldPercentInstitutions"))
    rev_growth = safe_float(info.get("revenueGrowth"))
    earn_growth = safe_float(info.get("earningsGrowth"))
    gross_margins = safe_float(info.get("grossMargins"))
    operating_margins = safe_float(info.get("operatingMargins"))
    profit_margins = safe_float(info.get("profitMargins"))
    dividend_yield = safe_float(info.get("dividendYield"))
    beta = safe_float(info.get("beta"))
    eps = safe_float(info.get("trailingEps") or info.get("forwardEps"))
    current_ratio = safe_float(info.get("currentRatio"))
    quick_ratio = safe_float(info.get("quickRatio"))
    shares_outstanding = safe_float(info.get("sharesOutstanding"))
    ocf_pat_ratio = safe_ratio(operating_cash_flow, net_income)
    ev_ocf = safe_ratio(enterprise_value, operating_cash_flow)
    capex_to_sales = safe_ratio(abs(capex) if capex is not None else None, revenue_latest)
    net_cash = (cash - total_debt) if cash is not None and total_debt is not None else None
    interest_coverage = safe_ratio(ebit, interest_expense)
    roce_proxy = safe_float(info.get("returnOnAssets"))
    incremental_roic = revenue_cagr_3y and operating_margins and (revenue_cagr_3y * (operating_margins or 0) * 2)

    return {
        "market_cap": market_cap,
        "enterprise_value": enterprise_value,
        "pe": pe,
        "pb": pb,
        "roe": roe,
        "roa": roa,
        "current_ratio": current_ratio,
        "quick_ratio": quick_ratio,
        "debt_to_equity": debt_to_equity,
        "revenue_growth": rev_growth,
        "earnings_growth": earn_growth,
        "gross_margin": gross_margins,
        "operating_margin": operating_margins,
        "profit_margin": profit_margins,
        "dividend_yield": dividend_yield,
        "beta": beta,
        "eps": eps,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "country": info.get("country"),
        "website": info.get("website"),
        "long_name": info.get("longName") or info.get("shortName") or info.get("symbol"),
        "currency": info.get("currency"),
        "business_summary": info.get("longBusinessSummary"),
        "insider_pct": insider_pct,
        "institutional_pct": institutional_pct,
        "shares_outstanding": shares_outstanding,
        "revenue_latest": revenue_latest,
        "revenue_prev": revenue_prev,
        "revenue_cagr_3y": revenue_cagr_3y,
        "net_income": net_income,
        "operating_cash_flow": operating_cash_flow,
        "free_cash_flow": free_cash_flow,
        "capex": capex,
        "capex_to_sales": capex_to_sales,
        "ocf_pat_ratio": ocf_pat_ratio,
        "ev_ocf": ev_ocf,
        "ev_ocf_sector_gap": 0.0,
        "net_cash": net_cash,
        "total_debt": total_debt,
        "cash": cash,
        "equity_book": equity,
        "interest_coverage": interest_coverage,
        "roce_proxy": roce_proxy,
        "incremental_roic_proxy": incremental_roic,
    }


def fetch_stock_snapshot(ticker: str, period: str = DEFAULT_LOOKBACK_PERIOD) -> StockSnapshot:
    yf_ticker = yf.Ticker(ticker)
    errors: List[str] = []

    try:
        info = yf_ticker.info or {}
    except Exception as exc:
        info = {}
        errors.append(f"Could not fetch info: {exc}")

    try:
        hist = yf_ticker.history(period=period, auto_adjust=True)
    except Exception as exc:
        hist = pd.DataFrame()
        errors.append(f"Could not fetch price history: {exc}")

    try:
        news = yf_ticker.news or []
    except Exception:
        news = []

    try:
        income_stmt = yf_ticker.income_stmt
    except Exception:
        income_stmt = pd.DataFrame()
    try:
        cashflow = yf_ticker.cashflow
    except Exception:
        cashflow = pd.DataFrame()
    try:
        balance_sheet = yf_ticker.balance_sheet
    except Exception:
        balance_sheet = pd.DataFrame()

    metrics: Dict[str, Any] = {}
    metrics.update(_history_metrics(hist))
    metrics.update(_fundamental_metrics(info, income_stmt, cashflow, balance_sheet))

    return StockSnapshot(
        ticker=ticker,
        info=info,
        price_history=hist,
        metrics=metrics,
        news=news[:12],
        errors=errors,
    )


def fetch_many(tickers: list[str], period: str = DEFAULT_LOOKBACK_PERIOD) -> list[StockSnapshot]:
    return [fetch_stock_snapshot(ticker, period=period) for ticker in tickers]
