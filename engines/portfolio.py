from __future__ import annotations

from typing import Any, Dict, List


def build_portfolio_groups(stocks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    groups = {"Strong Buy": [], "Buy": [], "Hold": [], "Avoid": [], "Sell": []}
    for stock in stocks:
        groups.setdefault(stock["verdict"], []).append(stock)
    return groups


def build_allocation_summary(stocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    total = sum(max(stock.get("allocation_pct", 0.0), 0) for stock in stocks) or 1.0
    summary = []
    for stock in stocks:
        raw = max(stock.get("allocation_pct", 0.0), 0)
        normalized = round(raw / total * 100, 1) if total and raw > 0 else 0.0
        summary.append({**stock, "allocation_pct_normalized": normalized})
    return summary
