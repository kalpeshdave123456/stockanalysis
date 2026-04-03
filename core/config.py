from __future__ import annotations

APP_TITLE = "Equity Research Studio - Framework Edition"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
MAX_TICKERS = 10
DEFAULT_LOOKBACK_PERIOD = "10y"
DEFAULT_STYLE = "Multibagger Hunt"
DISCLAIMER = (
    "For education and research only. Free data can be incomplete, delayed, inconsistent, and unsuitable for trading decisions on its own. "
    "This app uses heuristic scoring, market data proxies, and optional LLM interpretation. Always verify with annual reports, exchange filings, concalls, and official disclosures. "
    "Not investment advice."
)

SCORE_WEIGHTS = {
    "moat": 0.10,
    "lollapalooza": 0.06,
    "hundred_bagger": 0.07,
    "ses": 0.06,
    "valuation": 0.08,
    "forensic": 0.08,
    "five_forces": 0.05,
    "accounting": 0.06,
    "management": 0.08,
    "reinvestment": 0.08,
    "technical": 0.04,
    "risk": 0.04,
    "tam": 0.08,
    "variant": 0.04,
    "conviction": 0.08,
}

FISHER_POINTS = [
    "Large market opportunity",
    "Strong product/service edge",
    "R&D / innovation culture",
    "Healthy sales organization",
    "Good operating margin",
    "Durable margin outlook",
    "Depth in management",
    "Cost controls",
    "Industry-specific moat",
    "Long-range outlook",
    "Equity-friendly capital allocation",
    "Management candor",
    "Near-term profit discipline",
    "No major financing overhang",
    "Integrity / governance",
]
