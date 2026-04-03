from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List


def normalize_news_items(items: List[Dict[str, Any]] | None) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not items:
        return out
    for item in items[:12]:
        ts = item.get("providerPublishTime")
        published = ""
        if ts:
            try:
                published = datetime.fromtimestamp(ts).strftime("%d %b %Y")
            except Exception:
                published = ""
        title = item.get("title") or item.get("headline") or ""
        if not title:
            continue
        out.append(
            {
                "title": str(title),
                "source": str(item.get("publisher") or item.get("provider") or ""),
                "link": str(item.get("link") or ""),
                "published": published,
            }
        )
    return out
