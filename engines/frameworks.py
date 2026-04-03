from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from core.config import FISHER_POINTS, SCORE_WEIGHTS
from core.utils import clamp

NEGATIVE_HEADLINE_WORDS = [
    "fraud", "pledge", "auditor", "resign", "probe", "lawsuit", "fine", "controversy",
    "downgrade", "default", "esg", "governance", "warning", "restatement", "dilution", "warrant",
]
POSITIVE_HEADLINE_WORDS = [
    "contract", "launch", "approval", "growth", "partnership", "beat", "record", "expansion", "order",
]


@dataclass
class FrameworkResult:
    weighted_score: float
    verdict: str
    allocation_pct: float
    conviction_score: float
    moat_score: float
    lollapalooza_score: float
    hundred_bagger_score: float
    hundred_bagger_label: str
    ses_score: float
    valuation_score: float
    valuation_label: str
    forensic_score: float
    forensic_label: str
    five_forces_score: float
    accounting_score: float
    management_score: float
    reinvestment_score: float
    runway_years: float | None
    compounding_probability: str
    risk_score: float
    technical_score: float
    fraud_risk_score: float
    fraud_risk_label: str
    weinstein_stage: str
    three_year_cagr_forecast: float | None
    five_year_cagr_forecast: float | None
    moat_type: str
    moat_direction: str
    market_share_trend: str
    pricing_trend: str
    bull_points: List[str]
    bear_points: List[str]
    scuttlebutt_reality: str
    scuttlebutt_warnings: List[str]
    flywheel_description: str
    sell_rules: List[str]
    fisher_checklist: Dict[str, str]
    headline_flags: List[str]
    reasons: List[str]
    business_risk: float
    financial_risk: float
    valuation_risk: float
    governance_risk: float
    cycle_risk: float
    bear_case_price: float | None
    bear_case_downside: float | None
    time_horizon: str
    variant_perception_score: float
    ev_ocf_score: float
    reverse_dcf_growth: float | None
    entry_price: float | None
    tam_score: float
    tam_headroom: str


def _headline_flags(news: List[Dict[str, str]]) -> tuple[list[str], int, int]:
    flags, neg, pos = [], 0, 0
    for item in news[:8]:
        text = str(item.get("title", "")).lower()
        for word in NEGATIVE_HEADLINE_WORDS:
            if word in text:
                flags.append(item.get("title", ""))
                neg += 1
                break
        for word in POSITIVE_HEADLINE_WORDS:
            if word in text:
                pos += 1
                break
    return flags[:5], neg, pos


def _probability_label(score: float, high: float = 7.6, medium: float = 5.8) -> str:
    if score >= high:
        return "Yes"
    if score >= medium:
        return "Low Prob"
    return "No"


def _valuation_label(score: float) -> str:
    if score >= 7.5:
        return "Cheap/Fair"
    if score >= 5.5:
        return "Fair"
    return "Rich"


def _forensic_label(score: float) -> str:
    if score >= 8:
        return "Clean"
    if score >= 5.5:
        return "Monitor"
    if score >= 4:
        return "High Risk"
    return "Avoid"


def _verdict_from_score(score: float) -> tuple[str, float]:
    if score >= 8.3:
        return "Strong Buy", 10.0
    if score >= 7.2:
        return "Buy", 6.0
    if score >= 6.0:
        return "Hold", 3.0
    if score >= 4.8:
        return "Avoid", 0.0
    return "Sell", 0.0


def _business_type(metrics: Dict[str, Any], ai: Dict[str, Any]) -> str:
    ai_type = str(ai.get("business_type") or "").strip().title()
    if ai_type in {"Great", "Good", "Gruesome"}:
        return ai_type
    roe = metrics.get("roe") or 0
    rev = metrics.get("revenue_growth") or metrics.get("revenue_cagr_3y") or 0
    debt = metrics.get("debt_to_equity") or 0
    if roe >= 0.18 and rev >= 0.12 and debt < 100:
        return "Great"
    if roe < 0.06 or debt > 180:
        return "Gruesome"
    return "Good"


def analyze_stock(metrics: Dict[str, Any], news: List[Dict[str, str]], ai: Dict[str, Any] | None = None) -> FrameworkResult:
    ai = ai or {}
    headline_flags, neg_news, pos_news = _headline_flags(news)
    reasons: list[str] = []

    revenue_growth = metrics.get("revenue_growth") or metrics.get("revenue_cagr_3y") or 0
    earnings_growth = metrics.get("earnings_growth") or revenue_growth
    roe = metrics.get("roe") or 0
    debt_to_equity = metrics.get("debt_to_equity")
    operating_margin = metrics.get("operating_margin") or 0
    gross_margin = metrics.get("gross_margin") or 0
    insider_pct = metrics.get("insider_pct") or 0
    pe = metrics.get("pe")
    pb = metrics.get("pb")
    ev_ocf = metrics.get("ev_ocf")
    ev_ocf_sector_gap = metrics.get("ev_ocf_sector_gap") or 0
    ocf_pat_ratio = metrics.get("ocf_pat_ratio")
    capex_to_sales = metrics.get("capex_to_sales")
    pct_vs_200dma = metrics.get("pct_vs_200dma") or 0
    dividend_yield = metrics.get("dividend_yield") or 0
    volatility = metrics.get("volatility_1y") or 0
    cagr_5y_price = metrics.get("cagr_5y_price") or 0
    stage = metrics.get("weinstein_stage") or "Unknown"
    interest_coverage = metrics.get("interest_coverage")
    incremental_roic = metrics.get("incremental_roic_proxy") or 0
    price = metrics.get("price")
    market_cap = metrics.get("market_cap")

    moat_score = clamp(5 + roe * 11 + gross_margin * 3 + operating_margin * 4 + (0.5 if insider_pct >= 0.08 else 0) + (0.4 if pos_news >= neg_news else 0) - (0.6 if debt_to_equity and debt_to_equity > 120 else 0))
    moat_type = ai.get("moat_type") or ("Switching Costs / Network" if (metrics.get("sector") or "").lower() in {"technology", "communication services"} else "Scale / Distribution")
    moat_direction = ai.get("moat_direction") or ("Improving" if pos_news >= neg_news and revenue_growth >= 0.12 else "Stable" if revenue_growth >= 0.06 else "Weakening")

    lollapalooza_score = clamp(3.5 + moat_score * 0.22 + revenue_growth * 10 + roe * 6 + (0.8 if stage == "Stage II" else 0) + (0.4 if insider_pct > 0.05 else 0))
    hundred_bagger_score = clamp(2.5 + revenue_growth * 15 + roe * 8 + (1.0 if insider_pct >= 0.1 else 0) + (0.8 if capex_to_sales is not None and capex_to_sales < 0.08 else 0) + (0.8 if market_cap and market_cap < 15_000_000_000 else 0) - (1.0 if debt_to_equity and debt_to_equity > 120 else 0))
    hundred_bagger_label = _probability_label(hundred_bagger_score)
    ses_score = clamp(3 + moat_score * 0.30 + revenue_growth * 10 + operating_margin * 5 + (0.8 if ai.get("flywheel_description") else 0))

    valuation_score = clamp(5 + (1.4 if pe and pe <= 18 else 0) + (0.8 if pe and pe <= 25 else -0.8 if pe and pe > 40 else 0) + (0.6 if pb and pb <= 4 else -0.4 if pb and pb > 8 else 0) + (1.2 if dividend_yield >= 0.01 else 0) + (1.0 if ev_ocf and ev_ocf <= 15 else -0.6 if ev_ocf and ev_ocf > 25 else 0) + (0.7 if ev_ocf_sector_gap < -0.15 else -0.5 if ev_ocf_sector_gap > 0.15 else 0))
    valuation_label = _valuation_label(valuation_score)

    accounting_score = clamp(5 + (1.5 if ocf_pat_ratio and ocf_pat_ratio >= 0.9 else -1.5 if ocf_pat_ratio and ocf_pat_ratio < 0.6 else 0) + (1.0 if capex_to_sales is not None and capex_to_sales < 0.12 else -0.6 if capex_to_sales is not None and capex_to_sales > 0.25 else 0) + (0.6 if interest_coverage and interest_coverage > 4 else -0.6 if interest_coverage and interest_coverage < 2 else 0))
    management_score = clamp(5 + (1.0 if insider_pct >= 0.08 else 0.2 if insider_pct >= 0.02 else -0.3) + (0.8 if revenue_growth >= 0.12 else 0) + (0.7 if pos_news > neg_news else -0.5 if neg_news > pos_news else 0) + (0.5 if ai.get("management_notes") else 0))
    five_forces_score = clamp(4.5 + gross_margin * 4 + operating_margin * 4 + (0.7 if moat_direction == "Improving" else -0.5 if moat_direction == "Weakening" else 0))
    forensic_score = clamp(7.5 + (1.0 if ocf_pat_ratio and ocf_pat_ratio >= 1 else -1.0 if ocf_pat_ratio and ocf_pat_ratio < 0.6 else 0) + (0.8 if debt_to_equity is not None and debt_to_equity < 60 else -1.2 if debt_to_equity is not None and debt_to_equity > 120 else 0) - (0.8 * neg_news))
    forensic_label = _forensic_label(forensic_score)

    fraud_risk_score = clamp(10 - forensic_score + (0.7 if neg_news > 0 else 0), 1, 10)
    fraud_risk_label = "Clean" if fraud_risk_score <= 3.5 else "Monitor" if fraud_risk_score <= 5.5 else "High Risk" if fraud_risk_score <= 7 else "Avoid"
    reinvestment_score = clamp(3.5 + revenue_growth * 12 + incremental_roic * 8 + (0.8 if capex_to_sales is not None and capex_to_sales < 0.15 else -0.2 if capex_to_sales is not None and capex_to_sales > 0.25 else 0.3))
    runway_years = round(max(3.0, min(20.0, 6 + revenue_growth * 35 + incremental_roic * 15)), 1) if revenue_growth else None
    compounding_probability = "High" if reinvestment_score >= 7.8 else "Medium" if reinvestment_score >= 5.8 else "Low"
    technical_score = clamp(5 + (1.2 if stage == "Stage II" else 0.2 if stage == "Stage I" else -1.0 if stage == "Stage IV" else -0.3) + (0.8 if pct_vs_200dma > 0.05 else -0.8 if pct_vs_200dma < -0.08 else 0) + (0.5 if cagr_5y_price > 0.15 else -0.3 if cagr_5y_price < 0 else 0))
    risk_score = clamp(6.5 - (1.1 if volatility > 0.45 else 0) - (0.8 if debt_to_equity and debt_to_equity > 120 else 0) + (0.4 if stage == "Stage II" else 0))

    tam_score = clamp(4 + revenue_growth * 16 + incremental_roic * 6 + (0.8 if market_cap and market_cap < 50_000_000_000 else 0) + (0.5 if ai.get("tam_summary") and "large" in str(ai.get("tam_summary")).lower() else 0))
    tam_headroom = "High" if tam_score >= 7.5 else "Med" if tam_score >= 5.5 else "Low"
    variant_perception_score = clamp(5 + (0.8 if ai.get("variant_perception") and "under" in str(ai.get("variant_perception")).lower() else 0.2 if ai.get("variant_perception") else 0) + (0.5 if pos_news >= neg_news else -0.4))
    ev_ocf_score = clamp(5 + (1.4 if ev_ocf and ev_ocf <= 12 else 0.5 if ev_ocf and ev_ocf <= 18 else -0.6 if ev_ocf and ev_ocf > 25 else 0) + (1.0 if ev_ocf_sector_gap < -0.15 else -0.5 if ev_ocf_sector_gap > 0.15 else 0))
    reverse_dcf_growth = max(-0.02, min(0.35, (pe or 18) / 100 + dividend_yield)) if pe else None

    business_risk = clamp(6 - moat_score * 0.35 - (0.4 if moat_direction == "Improving" else -0.2 if moat_direction == "Weakening" else 0), 1, 5)
    financial_risk = clamp(3 + (1.0 if debt_to_equity and debt_to_equity > 120 else -0.5 if debt_to_equity is not None and debt_to_equity < 40 else 0) + (0.8 if ocf_pat_ratio and ocf_pat_ratio < 0.7 else -0.4 if ocf_pat_ratio and ocf_pat_ratio >= 1 else 0), 1, 5)
    valuation_risk = clamp(3 + (1.0 if pe and pe > 35 else -0.5 if pe and pe < 20 else 0) + (0.8 if valuation_label == "Rich" else -0.3 if valuation_label == "Cheap/Fair" else 0), 1, 5)
    governance_risk = clamp(2 + (1.0 if neg_news > 0 else 0) + (0.8 if fraud_risk_label in {"High Risk", "Avoid"} else 0), 1, 5)
    cycle_risk = clamp(3 + (0.7 if volatility > 0.4 else 0) + (0.7 if stage in {"Stage III", "Stage IV"} else -0.3 if stage == "Stage II" else 0), 1, 5)

    eps_cagr = earnings_growth or revenue_growth or 0.06
    if pe and pe > 0:
        target_pe_3 = pe * (0.95 if pe > 30 else 1.05 if pe < 18 else 1.0)
        target_pe_5 = pe * (0.90 if pe > 30 else 1.08 if pe < 18 else 1.02)
        pe_delta_3 = (target_pe_3 / pe) ** (1 / 3) - 1
        pe_delta_5 = (target_pe_5 / pe) ** (1 / 5) - 1
    else:
        pe_delta_3 = pe_delta_5 = 0
    three_year_cagr_forecast = max(-0.20, min(0.35, eps_cagr + pe_delta_3 + dividend_yield))
    five_year_cagr_forecast = max(-0.20, min(0.35, eps_cagr + pe_delta_5 + dividend_yield))

    bear_case_price = price * max(0.45, 1 - (0.20 + max(0, business_risk - 2) * 0.08 + max(0, valuation_risk - 2) * 0.07)) if price else None
    bear_case_downside = ((bear_case_price / price) - 1) if price and bear_case_price else None

    conviction_score = clamp(moat_score * 0.25 + (three_year_cagr_forecast * 20) * 0.25 + valuation_score * 0.20 + management_score * 0.20 + risk_score * 0.10)

    weighted_score = round(
        moat_score * SCORE_WEIGHTS["moat"]
        + lollapalooza_score * SCORE_WEIGHTS["lollapalooza"]
        + hundred_bagger_score * SCORE_WEIGHTS["hundred_bagger"]
        + ses_score * SCORE_WEIGHTS["ses"]
        + valuation_score * SCORE_WEIGHTS["valuation"]
        + forensic_score * SCORE_WEIGHTS["forensic"]
        + five_forces_score * SCORE_WEIGHTS["five_forces"]
        + accounting_score * SCORE_WEIGHTS["accounting"]
        + management_score * SCORE_WEIGHTS["management"]
        + reinvestment_score * SCORE_WEIGHTS["reinvestment"]
        + technical_score * SCORE_WEIGHTS["technical"]
        + risk_score * SCORE_WEIGHTS["risk"]
        + tam_score * SCORE_WEIGHTS["tam"]
        + variant_perception_score * SCORE_WEIGHTS["variant"]
        + conviction_score * SCORE_WEIGHTS["conviction"],
        2,
    )
    verdict, allocation_pct = _verdict_from_score(weighted_score)
    if conviction_score >= 8.0 and verdict in {"Strong Buy", "Buy"}:
        allocation_pct = 10.0 if verdict == "Strong Buy" else 6.0
    elif conviction_score >= 6.0 and verdict in {"Buy", "Hold"}:
        allocation_pct = 5.0 if verdict == "Buy" else 3.0
    elif verdict in {"Avoid", "Sell"}:
        allocation_pct = 0.0

    time_horizon = "Long-term compounder 5–10 yrs" if hundred_bagger_score >= 7 and tam_score >= 7 else "Medium-term 3–5 yrs" if weighted_score >= 6 else "Tactical 1–3 yrs"
    entry_price = price * 0.95 if price and verdict in {"Strong Buy", "Buy"} and valuation_label != "Rich" else price * 0.88 if price and ev_ocf_score >= 7 else None

    if hundred_bagger_label == "Yes":
        reasons.append("High reinvestment runway and ownership alignment support long-duration compounding.")
    if valuation_label == "Rich":
        reasons.append("Valuation already discounts a lot of optimism.")
    if forensic_label != "Clean":
        reasons.append("Cash conversion / leverage / headline flags need more work.")
    if stage == "Stage II":
        reasons.append("Price trend is supportive above long-term averages.")

    bull_points = [
        f"Moat {moat_score:.1f}/10 with {moat_direction.lower()} direction.",
        f"Reinvestment {reinvestment_score:.1f}/10; runway about {runway_years if runway_years else 'n/a'} years.",
        f"3Y expected CAGR {three_year_cagr_forecast * 100:.1f}% under base assumptions.",
    ]
    bear_points = [
        f"Forensic {forensic_label}; fraud risk {fraud_risk_label}.",
        f"Valuation {valuation_label.lower()} with P/E {pe:.1f}." if pe else "Valuation data incomplete.",
        f"Bear-case price {bear_case_price:.2f} ({bear_case_downside * 100:.1f}%)." if bear_case_price and bear_case_downside is not None else "Bear-case price unavailable.",
    ]
    scuttlebutt_reality = ai.get("scuttlebutt_reality") or f"Narrative appears {'stronger' if pos_news >= neg_news else 'weaker'} than headline tone suggests."
    scuttlebutt_warnings = ai.get("scuttlebutt_warnings") or (["Negative headline cluster observed."] if neg_news else ["No major external warning in available headlines."])
    flywheel = ai.get("flywheel_description") or "Scale -> margin -> reinvestment loop not clearly proven with free data."
    sell_rules = ai.get("sell_rules") or [
        "Exit if ROCE/returns on capital slip structurally below acceptable range.",
        "Reduce if growth drops below 10% and cash conversion weakens.",
        "Sell if leverage spikes or governance signals worsen.",
        "Trim if valuation runs far ahead of fundamentals.",
    ]

    fisher_signals = [
        revenue_growth >= 0.12,
        gross_margin >= 0.35 or operating_margin >= 0.18,
        pos_news >= neg_news,
        revenue_growth >= 0.10,
        operating_margin >= 0.15,
        operating_margin >= 0.12 and gross_margin >= 0.30,
        insider_pct >= 0.03,
        ocf_pat_ratio is None or ocf_pat_ratio >= 0.9,
        moat_score >= 6.5,
        reinvestment_score >= 6.5,
        debt_to_equity is None or debt_to_equity < 100,
        neg_news == 0,
        earnings_growth >= 0.1 if earnings_growth is not None else False,
        interest_coverage is None or interest_coverage > 2,
        forensic_score >= 6.0,
    ]
    fisher_checklist = {title: ("Yes" if signal else "Needs work") for title, signal in zip(FISHER_POINTS, fisher_signals)}
    market_share_trend = "Improving" if revenue_growth >= 0.12 else "Stable" if revenue_growth >= 0.05 else "Weak"
    pricing_trend = "Strong" if operating_margin >= 0.20 else "Okay" if gross_margin >= 0.30 else "Weak"

    return FrameworkResult(
        weighted_score=weighted_score,
        verdict=verdict,
        allocation_pct=allocation_pct,
        conviction_score=round(conviction_score, 1),
        moat_score=round(moat_score, 1),
        lollapalooza_score=round(lollapalooza_score, 1),
        hundred_bagger_score=round(hundred_bagger_score, 1),
        hundred_bagger_label=hundred_bagger_label,
        ses_score=round(ses_score, 1),
        valuation_score=round(valuation_score, 1),
        valuation_label=valuation_label,
        forensic_score=round(forensic_score, 1),
        forensic_label=forensic_label,
        five_forces_score=round(five_forces_score, 1),
        accounting_score=round(accounting_score, 1),
        management_score=round(management_score, 1),
        reinvestment_score=round(reinvestment_score, 1),
        runway_years=runway_years,
        compounding_probability=compounding_probability,
        risk_score=round(risk_score, 1),
        technical_score=round(technical_score, 1),
        fraud_risk_score=round(fraud_risk_score, 1),
        fraud_risk_label=fraud_risk_label,
        weinstein_stage=stage,
        three_year_cagr_forecast=three_year_cagr_forecast,
        five_year_cagr_forecast=five_year_cagr_forecast,
        moat_type=moat_type,
        moat_direction=moat_direction,
        market_share_trend=market_share_trend,
        pricing_trend=pricing_trend,
        bull_points=bull_points,
        bear_points=bear_points,
        scuttlebutt_reality=scuttlebutt_reality,
        scuttlebutt_warnings=scuttlebutt_warnings,
        flywheel_description=flywheel,
        sell_rules=sell_rules,
        fisher_checklist=fisher_checklist,
        headline_flags=headline_flags,
        reasons=reasons,
        business_risk=round(business_risk, 1),
        financial_risk=round(financial_risk, 1),
        valuation_risk=round(valuation_risk, 1),
        governance_risk=round(governance_risk, 1),
        cycle_risk=round(cycle_risk, 1),
        bear_case_price=bear_case_price,
        bear_case_downside=bear_case_downside,
        time_horizon=time_horizon,
        variant_perception_score=round(variant_perception_score, 1),
        ev_ocf_score=round(ev_ocf_score, 1),
        reverse_dcf_growth=reverse_dcf_growth,
        entry_price=entry_price,
        tam_score=round(tam_score, 1),
        tam_headroom=tam_headroom,
    )


def to_dict(result: FrameworkResult) -> Dict[str, Any]:
    return asdict(result)
