from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import APP_TITLE, DEFAULT_GEMINI_MODEL, DEFAULT_LOOKBACK_PERIOD, DEFAULT_STYLE, DISCLAIMER, MAX_TICKERS
from core.utils import asof_text, compact_join, normalize_tickers, num, pct
from engines.frameworks import analyze_stock
from engines.portfolio import build_allocation_summary, build_portfolio_groups
from llm.gemini_client import batch_empty_ai, call_gemini_batch
from providers.market_data import fetch_many
from providers.news_provider import normalize_news_items
from reporting.report_builder import render_html_report

st.set_page_config(page_title=APP_TITLE, page_icon="📈", layout="wide")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --bg:#0a0c10; --bg2:#111318; --bg3:#181c24; --panel:#1a1e28; --border:#252b3a;
          --accent:#00d4aa; --accent2:#ff6b2b; --accent3:#5b8dee; --accent4:#f7c948;
          --green:#2ecc71; --red:#e74c3c; --yellow:#f39c12;
          --text:#edf2f7; --text2:#b7c2d7; --text3:#7b869d;
        }
        .stApp {
          background:
            radial-gradient(ellipse at top left, rgba(0,212,170,.06) 0%, transparent 45%),
            radial-gradient(ellipse at top right, rgba(91,141,238,.07) 0%, transparent 45%),
            linear-gradient(180deg, var(--bg) 0%, #0c1016 100%);
          color: var(--text);
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] {
          background: linear-gradient(180deg, #0e1218 0%, #111827 100%);
          border-right:1px solid var(--border);
        }
        .block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1500px; }
        h1,h2,h3 { color:#fff; }
        .hero-ref {
          background: linear-gradient(135deg, #0d1117 0%, #111827 50%, #0d1117 100%);
          border:1px solid var(--border); border-radius:14px; padding:26px 28px 22px;
          position:relative; overflow:hidden; margin-bottom:18px;
        }
        .hero-ref:before {
          content:''; position:absolute; inset:0;
          background: radial-gradient(ellipse at 20% 50%, rgba(0,212,170,0.07) 0%, transparent 60%), radial-gradient(ellipse at 80% 50%, rgba(91,141,238,0.07) 0%, transparent 60%);
          pointer-events:none;
        }
        .hero-grid { position:relative; z-index:1; display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; }
        .hero-tag { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:11px; color:var(--accent); letter-spacing:3px; text-transform:uppercase; margin-bottom:8px; }
        .hero-title { font-size:48px; line-height:0.95; letter-spacing:2px; font-weight:900; color:#fff; }
        .hero-sub { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; color:var(--text2); margin-top:8px; }
        .hero-right { text-align:right; padding-top:8px; }
        .hero-date { display:inline-block; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; color:var(--accent); border:1px solid rgba(0,212,170,0.3); padding:4px 12px; border-radius:3px; }
        .hero-count { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:11px; color:var(--text3); margin-top:8px; }
        .kpi-row { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:14px; margin: 0 0 18px 0; }
        .kpi-card-ref { background: linear-gradient(180deg, #131924 0%, #0f141d 100%); border:1px solid var(--border); border-radius:10px; padding:16px 18px; }
        .kpi-lbl { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color:var(--text3); text-transform:uppercase; font-size:11px; letter-spacing:1px; }
        .kpi-val { color:#fff; font-size:34px; line-height:1.1; margin-top:8px; font-weight:800; }
        .kpi-sub { color:var(--text2); font-size:12px; margin-top:6px; }
        .section-title { font-size:28px; letter-spacing:2px; color:var(--accent); margin:12px 0 4px; font-weight:900; }
        .section-sub { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; color:var(--text3); margin-bottom:18px; }
        .table-shell { overflow-x:auto; border-radius:8px; border:1px solid var(--border); margin-bottom:24px; }
        table.score-table { width:100%; border-collapse:collapse; }
        .score-table thead tr { background:var(--bg3); border-bottom:1px solid var(--border); }
        .score-table th { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:10px; letter-spacing:1px; text-transform:uppercase; color:var(--text3); padding:11px 12px; text-align:left; white-space:nowrap; }
        .score-table td { padding:10px 12px; font-size:13px; color:var(--text); border-bottom:1px solid rgba(37,43,58,0.65); white-space:nowrap; }
        .score-table tr:hover td { background:rgba(255,255,255,.025); }
        .td-name { font-weight:600; color:#fff; }
        .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
        .badge { display:inline-block; padding:3px 8px; border-radius:3px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:10px; letter-spacing:1px; border:1px solid transparent; }
        .badge-sb { background:rgba(0,212,170,0.1); color:var(--accent); border-color: rgba(0,212,170,0.3); }
        .badge-buy { background:rgba(46,204,113,0.1); color:var(--green); border-color: rgba(46,204,113,0.3); }
        .badge-hold { background:rgba(247,201,72,0.1); color:var(--accent4); border-color: rgba(247,201,72,0.3); }
        .badge-avoid, .badge-sell { background:rgba(231,76,60,0.1); color:var(--red); border-color: rgba(231,76,60,0.3); }
        .badge-watch { background:rgba(91,141,238,0.1); color:var(--accent3); border-color: rgba(91,141,238,0.3); }
        .score-bar { display:flex; align-items:center; gap:8px; }
        .bar-track { width:72px; height:5px; background:var(--border); border-radius:4px; overflow:hidden; }
        .bar-fill { height:100%; border-radius:4px; background:var(--accent); }
        .bar-green { background:var(--green); } .bar-yellow { background:var(--yellow);} .bar-red {background:var(--red);} .bar-blue{background:var(--accent3);} .bar-accent{background:var(--accent);} 
        .score-num { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:11px; color:var(--text2); }
        .small-muted { color:var(--text3); font-size:12px; }
        .stTabs [data-baseweb="tab-list"] { gap:0; overflow-x:auto; }
        .stTabs [data-baseweb="tab"] { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:11px; text-transform:uppercase; color:var(--text3); border-bottom:2px solid transparent; border-radius:0; padding:14px 18px; background:var(--bg2); }
        .stTabs [aria-selected="true"] { color:var(--accent)!important; border-bottom-color:var(--accent)!important; background: rgba(0,212,170,0.04)!important; }
        .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:20px 24px; }
        .stDownloadButton > button, .stButton > button { border-radius:8px; background: linear-gradient(90deg,#0ea5e9,#2563eb); color:white; border:none; }
        .footer-note { margin-top:20px; padding:14px 16px; border-top:1px solid var(--border); color:var(--text2); font-size:13px; }
        @media(max-width:900px){ .kpi-row{grid-template-columns:1fr 1fr;} .hero-title{font-size:36px;} .hero-right{text-align:left;} }
        </style>
        """,
        unsafe_allow_html=True,
    )


def chart_price(history: pd.DataFrame, ticker: str):
    fig = go.Figure()
    if history is None or history.empty:
        fig.update_layout(height=280, template="plotly_dark")
        return fig
    fig.add_trace(go.Scatter(x=history.index, y=history["Close"], mode="lines", name=ticker, line=dict(width=2.4)))
    if len(history) >= 50:
        fig.add_trace(go.Scatter(x=history.index, y=history["Close"].rolling(50).mean(), mode="lines", name="50 DMA", opacity=0.65))
    if len(history) >= 200:
        fig.add_trace(go.Scatter(x=history.index, y=history["Close"].rolling(200).mean(), mode="lines", name="200 DMA", opacity=0.65))
    style_fig(fig, height=300)
    fig.update_traces(line=dict(color="#7dd3fc", width=2.5))
    return fig


def build_ai_payload(snapshot, style: str) -> Dict[str, Any]:
    m = snapshot.metrics
    compact_metrics = {
        "long_name": m.get("long_name"),
        "sector": m.get("sector"),
        "industry": m.get("industry"),
        "market_cap": m.get("market_cap"),
        "revenue_growth": m.get("revenue_growth") or m.get("revenue_cagr_3y"),
        "earnings_growth": m.get("earnings_growth"),
        "roe": m.get("roe"),
        "operating_margin": m.get("operating_margin"),
        "gross_margin": m.get("gross_margin"),
        "debt_to_equity": m.get("debt_to_equity"),
        "ocf_pat_ratio": m.get("ocf_pat_ratio"),
        "ev_ocf": m.get("ev_ocf"),
        "insider_pct": m.get("insider_pct"),
        "business_summary": (m.get("business_summary") or "")[:450],
    }
    return {
        "ticker": snapshot.ticker,
        "style": style,
        "metrics": compact_metrics,
        "recent_headlines": [n.get("title") for n in normalize_news_items(snapshot.news)[:3]],
    }


def enrich_record(snapshot, ai: Dict[str, Any], result):
    metrics = snapshot.metrics
    business_type = ai.get("business_type") or "Good"
    return {
        "ticker": snapshot.ticker,
        "long_name": metrics.get("long_name") or snapshot.ticker,
        "business_type": business_type,
        "sector": metrics.get("sector") or "—",
        "industry": metrics.get("industry") or "—",
        "weighted_score": result.weighted_score,
        "verdict": result.verdict,
        "allocation_pct": result.allocation_pct,
        "conviction_score": result.conviction_score,
        "moat_score": result.moat_score,
        "lollapalooza_score": result.lollapalooza_score,
        "hundred_bagger_score": result.hundred_bagger_score,
        "hundred_bagger_label": result.hundred_bagger_label,
        "ses_score": result.ses_score,
        "valuation_score": result.valuation_score,
        "valuation_label": result.valuation_label,
        "forensic_score": result.forensic_score,
        "forensic_label": result.forensic_label,
        "five_forces_score": result.five_forces_score,
        "accounting_score": result.accounting_score,
        "management_score": result.management_score,
        "reinvestment_score": result.reinvestment_score,
        "runway_years": result.runway_years,
        "compounding_probability": result.compounding_probability,
        "risk_score": result.risk_score,
        "technical_score": result.technical_score,
        "fraud_risk_score": result.fraud_risk_score,
        "fraud_risk_label": result.fraud_risk_label,
        "weinstein_stage": result.weinstein_stage,
        "three_year_cagr_forecast": result.three_year_cagr_forecast,
        "five_year_cagr_forecast": result.five_year_cagr_forecast,
        "three_year_cagr_forecast_text": pct(result.three_year_cagr_forecast),
        "five_year_cagr_forecast_text": pct(result.five_year_cagr_forecast),
        "moat_type": result.moat_type,
        "moat_direction": result.moat_direction,
        "market_share_trend": result.market_share_trend,
        "pricing_trend": result.pricing_trend,
        "thesis": ai.get("thesis") or result.bull_points,
        "anti_thesis": ai.get("anti_thesis") or result.bear_points,
        "thesis_text": compact_join(ai.get("thesis") or result.bull_points, sep=" | "),
        "anti_thesis_text": compact_join(ai.get("anti_thesis") or result.bear_points, sep=" | "),
        "variant_perception": ai.get("variant_perception") or "Base-vs-market gap not strong enough with current data.",
        "variant_perception_score": result.variant_perception_score,
        "scuttlebutt_reality": result.scuttlebutt_reality,
        "scuttlebutt_warnings": result.scuttlebutt_warnings,
        "scuttlebutt_warnings_text": compact_join(result.scuttlebutt_warnings, sep=" | "),
        "flywheel_description": result.flywheel_description,
        "sell_rules": result.sell_rules,
        "sell_rules_text": compact_join(result.sell_rules, sep=" | "),
        "bull_points": result.bull_points,
        "bear_points": result.bear_points,
        "bear_text": compact_join(result.bear_points, sep=" | "),
        "fisher_checklist": result.fisher_checklist,
        "headline_flags": result.headline_flags,
        "headline_flags_text": compact_join(result.headline_flags, sep=" | "),
        "reasons": result.reasons,
        "reasons_text": compact_join(result.reasons, sep=" | "),
        "news": normalize_news_items(snapshot.news),
        "metrics": metrics,
        "history": snapshot.price_history,
        "errors": snapshot.errors,
        "price_text": num(metrics.get("price")),
        "pe_text": num(metrics.get("pe")),
        "pct_vs_200dma_text": pct(metrics.get("pct_vs_200dma")),
        "incremental_roic_text": pct(metrics.get("incremental_roic_proxy")),
        "runway_years_text": num(result.runway_years, 1) if result.runway_years is not None else "—",
        "business_risk": result.business_risk,
        "financial_risk": result.financial_risk,
        "valuation_risk": result.valuation_risk,
        "governance_risk": result.governance_risk,
        "cycle_risk": result.cycle_risk,
        "bear_case_price": result.bear_case_price,
        "bear_case_downside": result.bear_case_downside,
        "time_horizon": result.time_horizon,
        "ev_ocf_score": result.ev_ocf_score,
        "reverse_dcf_growth": result.reverse_dcf_growth,
        "entry_price": result.entry_price,
        "tam_score": result.tam_score,
        "tam_headroom": result.tam_headroom,
        "tam_summary": ai.get("tam_summary") or "Proxy-based TAM view only.",
        "edge_summary": ai.get("edge_summary") or "No additional AI edge summary.",
    }


def build_payload_for_report(stocks: List[Dict[str, Any]], feedback_name: str, feedback_email: str) -> Dict[str, Any]:
    allocation_groups = build_portfolio_groups(stocks)
    forensic_rows, fisher_rows = [], []
    for s in stocks:
        metrics = s["metrics"]
        forensic_rows.append({
            "Stock": s["ticker"],
            "CFO/PAT": num(metrics.get("ocf_pat_ratio"), 2),
            "D/E": num(metrics.get("debt_to_equity"), 2),
            "Promoter%": pct(metrics.get("insider_pct")),
            "Red flags": s["headline_flags_text"] or s["scuttlebutt_warnings_text"],
            "Beneish signals": "Proxy only / limited on free data",
            "Story Valid": "Yes" if s["forensic_score"] >= 6 else "Needs audit",
            "Verdict": s["forensic_label"],
        })
        row = {"Company": s["ticker"]}
        row.update(s["fisher_checklist"])
        fisher_rows.append(row)

    ses_top = sorted(stocks, key=lambda x: x["ses_score"], reverse=True)[:10]
    hundred_bagger_top = sorted(stocks, key=lambda x: x["hundred_bagger_score"], reverse=True)[:10]
    lollapalooza_candidates = [s for s in stocks if s["lollapalooza_score"] >= 7][:10]
    ev_ocf_top = [s for s in stocks if s["ev_ocf_score"] >= 7 and s["verdict"] in {"Strong Buy", "Buy"}]

    return {
        "title": APP_TITLE,
        "stocks": stocks,
        "allocation_groups": allocation_groups,
        "forensic_rows": forensic_rows,
        "ses_top": ses_top,
        "hundred_bagger_top": hundred_bagger_top,
        "fisher_rows": fisher_rows,
        "lollapalooza_candidates": lollapalooza_candidates,
        "ev_ocf_top": ev_ocf_top,
        "feedback_name": feedback_name,
        "feedback_email": feedback_email,
    }


def verdict_chip_class(verdict: str) -> str:
    mapping = {
        "Strong Buy": "chip-green",
        "Buy": "chip-blue",
        "Hold": "chip-amber",
        "Avoid": "chip-red",
        "Sell": "chip-red",
    }
    return mapping.get(verdict, "chip-blue")


def style_fig(fig, height: int = 340):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#edf4ff"),
        margin=dict(l=12, r=12, t=42, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig




def badge_class(verdict: str) -> str:
    mapping = {"Strong Buy": "badge-sb", "Buy": "badge-buy", "Hold": "badge-hold", "Avoid": "badge-avoid", "Sell": "badge-sell"}
    return mapping.get(verdict, "badge-watch")


def render_top_header(records: List[Dict[str, Any]]) -> None:
    top = records[0]
    html_block = f"""
    <div class='hero-ref'>
      <div class='hero-grid'>
        <div>
          <div class='hero-tag'>Multi-Framework Equity Research</div>
          <div class='hero-title'>{len(records)}-STOCK<br>DEEP DIVE</div>
          <div class='hero-sub'>Mayer · Dorsey · Lynch · Munger · Graham · Marks · Wanger · Fisher · Phelps · Sleep</div>
        </div>
        <div class='hero-right'>
          <div class='hero-date'>{asof_text()}</div>
          <div class='hero-count'>{len(records)} Stocks | User-selected equities</div>
          <div class='hero-count'>Top pick: {html.escape(top['ticker'])} | Top verdict: {html.escape(top['verdict'])}</div>
        </div>
      </div>
    </div>
    """
    st.markdown(html_block, unsafe_allow_html=True)


def render_kpi_row(records: List[Dict[str, Any]]) -> None:
    top = records[0]
    avg_score = sum(r["weighted_score"] for r in records) / max(len(records), 1)
    buy_count = len([r for r in records if r["verdict"] in {"Strong Buy", "Buy"}])
    cards = [
        ("Stocks", str(len(records)), f"Avg score {avg_score:.2f}"),
        ("Top pick", html.escape(top["ticker"]), html.escape(top["business_type"])),
        ("Top score", f"{top['weighted_score']:.2f}", f"Conviction {top['conviction_score']}"),
        ("Top verdict", html.escape(top["verdict"]), f"{buy_count} buy-rated names"),
    ]
    inner = ''.join([f"<div class='kpi-card-ref'><div class='kpi-lbl'>{a}</div><div class='kpi-val'>{b}</div><div class='kpi-sub'>{c}</div></div>" for a,b,c in cards])
    st.markdown(f"<div class='kpi-row'>{inner}</div>", unsafe_allow_html=True)


def _score_bar(val: float, kind: str = 'accent') -> str:
    width = max(0, min(100, float(val) * 10))
    return f"<div class='score-bar'><div class='bar-track'><div class='bar-fill bar-{kind}' style='width:{width:.0f}%'></div></div><span class='score-num'>{val:.1f}</span></div>"


def render_master_scorecard(records: List[Dict[str, Any]]) -> None:
    headers = ["#","Company","Business Type","Verdict","Moat /10","Lolla /10","100x","SES","Alloc %","Valuation","3Y CAGR","Weinstein","vs 200DMA","Forensic","Five Forces","Accounting","Management","Fraud Risk","Risk Score"]
    rows = []
    for i, r in enumerate(records, start=1):
        company = f"<span class='td-name'>{html.escape(r['long_name'])}</span>"
        bt = f"{html.escape(r['business_type'])} / {html.escape(r['verdict'])}"
        valuation_badge = f"<span class='badge {('badge-buy' if r['valuation_score']>=7 else 'badge-hold' if r['valuation_score']>=5 else 'badge-avoid')}'>{html.escape(r['valuation_label'])}</span>"
        row = [
            f"<span class='mono'>{i:02d}</span>",
            company,
            html.escape(bt),
            f"<span class='badge {badge_class(r['verdict'])}'>{html.escape(r['verdict'])}</span>",
            _score_bar(r['moat_score'], 'accent'),
            _score_bar(r['lollapalooza_score'], 'green'),
            f"<span class='badge {'badge-sb' if r['hundred_bagger_label']=='Yes' else 'badge-watch' if 'Low' in r['hundred_bagger_label'] else 'badge-hold'}'>{html.escape(r['hundred_bagger_label'])}</span>",
            f"<span class='mono'>{r['ses_score']}</span>",
            f"<span class='mono'>{r['allocation_pct_normalized']}%</span>",
            valuation_badge,
            f"<span class='mono'>{html.escape(r['three_year_cagr_forecast_text'])}</span>",
            f"<span class='badge {'badge-buy' if '2' in r['weinstein_stage'] else 'badge-hold'}'>{html.escape(r['weinstein_stage'])}</span>",
            f"<span class='mono'>{html.escape(r['pct_vs_200dma_text'])}</span>",
            f"<span class='badge {'badge-buy' if r['forensic_label']=='Clean' else 'badge-hold' if r['forensic_label']=='Monitor' else 'badge-avoid'}'>{html.escape(r['forensic_label'])}</span>",
            f"<span class='mono'>{r['five_forces_score']}</span>",
            f"<span class='mono'>{r['accounting_score']}</span>",
            f"<span class='mono'>{r['management_score']}</span>",
            f"<span class='badge {'badge-buy' if r['fraud_risk_label']=='Clean' else 'badge-hold' if r['fraud_risk_label']=='Monitor' else 'badge-avoid'}'>{html.escape(r['fraud_risk_label'])}</span>",
            f"<span class='mono'>{r['risk_score']}</span>",
        ]
        rows.append('<tr>' + ''.join([f'<td>{cell}</td>' for cell in row]) + '</tr>')
    thead = ''.join([f'<th>{h}</th>' for h in headers])
    table = f"<div class='section-title'>MASTER SCORECARD</div><div class='section-sub'>All {len(records)} stocks ranked by conviction score · generated {asof_text()}</div><div class='table-shell'><table class='score-table'><thead><tr>{thead}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    st.markdown(table, unsafe_allow_html=True)

def main() -> None:
    inject_css()

    with st.sidebar:
        st.markdown("### Settings")
        st.caption("Gemini key help")
        st.markdown("1. Go to Google AI Studio  ")
        st.markdown("2. Create / sign in to your Google account  ")
        st.markdown("3. Open **Get API key**  ")
        st.markdown("4. Create key and paste it here  ")
        gemini_key = st.text_input("Gemini API Key", type="password", help="Optional. App still works without AI commentary.")
        st.caption("Token control: the app sends one compressed request for all selected stocks and no raw JSON output.")
        model = st.text_input("Gemini model", value=DEFAULT_GEMINI_MODEL)
        lookback = st.selectbox("Price history", ["5y", "10y", "max"], index=1)
        style = st.selectbox("Analysis style", [DEFAULT_STYLE, "Quality Compounders", "Value + Quality", "Balanced"])
        feedback_name = st.text_input("Feedback name", value="Kalpesh Dave")
        feedback_email = st.text_input("Feedback email", value="kalpeshdave@gmail.com")

    raw = st.text_area(f"Enter up to {MAX_TICKERS} ticker symbols", value="RELIANCE.NS, TCS.NS, HDFCBANK.NS")
    analyze = st.button("Run analysis", type="primary")

    if not analyze:
        st.info("Enter tickers and click Run analysis.")
        return

    tickers = normalize_tickers(raw)[:MAX_TICKERS]
    if not tickers:
        st.error("Please enter at least one valid ticker.")
        return

    with st.spinner("Fetching market data..."):
        snapshots = fetch_many(tickers, period=lookback)

    ai_by_ticker = batch_empty_ai(tickers)
    if gemini_key.strip():
        try:
            payloads = [build_ai_payload(s, style) for s in snapshots]
            ai_by_ticker.update(call_gemini_batch(gemini_key.strip(), payloads, model=model.strip() or DEFAULT_GEMINI_MODEL))
        except Exception as exc:
            st.warning(f"Gemini batch call failed. Using rule-based mode. {exc}")

    records = []
    for snap in snapshots:
        ai = ai_by_ticker.get(snap.ticker, {})
        result = analyze_stock(snap.metrics, normalize_news_items(snap.news), ai)
        records.append(enrich_record(snap, ai, result))

    records = build_allocation_summary(sorted(records, key=lambda x: x["weighted_score"], reverse=True))
    df = pd.DataFrame([
        {
            "Rank": i + 1,
            "Company": r["ticker"],
            "Business Type": r["business_type"],
            "Verdict": r["verdict"],
            "Score": r["weighted_score"],
            "Moat": r["moat_score"],
            "100x": r["hundred_bagger_label"],
            "SES": r["ses_score"],
            "Valuation": r["valuation_label"],
            "3Y CAGR": r["three_year_cagr_forecast_text"],
            "Forensic": r["forensic_label"],
            "Fraud": r["fraud_risk_label"],
            "Conviction": r["conviction_score"],
            "Alloc %": r["allocation_pct_normalized"],
        }
        for i, r in enumerate(records)
    ])

    render_top_header(records)
    render_kpi_row(records)
    render_master_scorecard(records)

    chart_df = pd.DataFrame({"Company": [r["ticker"] for r in records], "Score": [r["weighted_score"] for r in records], "Conviction": [r["conviction_score"] for r in records], "Allocation": [r["allocation_pct_normalized"] for r in records], "3Y CAGR": [r["three_year_cagr_forecast"] for r in records]})
    dash_tab, alloc_tab, deep_tab, forensic_tab, framework_tab, ses_tab, hundred_tab, fisher_tab, lolla_tab, runway_tab, risk_tab, moat_tab = st.tabs(["A · Master Scorecard", "B · Portfolio Allocation", "C · Deep Dive", "D · Forensic Heatmap", "E · Frameworks", "G · SES Top 10", "H · 100-Bagger", "I · Fisher 15-Point", "J · Lollapalooza", "K · Reinvestment Runway", "S17-S24 · Risk/TAM/DCF", "L · Moat Directionality"])

    with alloc_tab:
        st.markdown("<div class='section-title'>PORTFOLIO ALLOCATION</div><div class='section-sub'>Grouped by verdict buckets and suggested sizing</div>", unsafe_allow_html=True)
        col1, col2 = st.columns([1.15, .85])
        with col1:
            fig1 = px.bar(chart_df, x="Company", y="Score", title="Final score by stock", text_auto=True)
            fig1.update_traces(marker_line_width=0, marker_color="#7dd3fc")
            style_fig(fig1, height=365)
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            groups = build_portfolio_groups(records)
            bucket_df = pd.DataFrame({"Bucket": list(groups.keys()), "Count": [len(v) for v in groups.values()]})
            fig3 = px.pie(bucket_df, names="Bucket", values="Count", hole=0.52, title="Verdict mix")
            style_fig(fig3, height=365)
            st.plotly_chart(fig3, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig2 = px.bar(chart_df, x="Company", y="Allocation", title="Suggested allocation %", text_auto=True)
            fig2.update_traces(marker_line_width=0, marker_color="#f6c65b")
            style_fig(fig2, height=350)
            st.plotly_chart(fig2, use_container_width=True)
        with col4:
            fig4 = px.scatter(chart_df, x="Score", y="Allocation", size="Conviction", text="Company", title="Score vs allocation vs conviction")
            fig4.update_traces(textposition="top center", marker=dict(color="#34d399", line=dict(width=1, color="#dffcf1")))
            style_fig(fig4, height=350)
            st.plotly_chart(fig4, use_container_width=True)

    with dash_tab:
        st.markdown("<div class='section-title'>MASTER SCORECARD SNAPSHOT</div><div class='section-sub'>Use the tabs below for the full A–L framework detail views.</div>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

    with deep_tab:
        st.markdown("<div class='section-title'>Deep dive</div>", unsafe_allow_html=True)
        for r in records:
            with st.container():
                st.markdown(f"<div class='card'><h3 style='margin-top:0'>{r['ticker']} — {r['long_name']}</h3><div class='pill-row'><span class='chip chip-gold'>{r['business_type']}</span><span class='chip {verdict_chip_class(r['verdict'])}'>{r['verdict']}</span><span class='chip chip-blue'>{r['weinstein_stage']}</span><span class='chip chip-blue'>3Y {r['three_year_cagr_forecast_text']}</span><span class='chip chip-blue'>5Y {r['five_year_cagr_forecast_text']}</span><span class='chip chip-amber'>{r['time_horizon']}</span></div>", unsafe_allow_html=True)
                a, b = st.columns([1.2, 1])
                with a:
                    st.plotly_chart(chart_price(r["history"], r["ticker"]), use_container_width=True)
                with b:
                    metrics_tbl = pd.DataFrame({
                        "Metric": ["Weighted Score", "Conviction", "Moat", "SES", "Forensic", "Fraud Risk", "TAM", "Time Horizon", "Entry Price"],
                        "Value": [r["weighted_score"], r["conviction_score"], r["moat_score"], r["ses_score"], r["forensic_label"], r["fraud_risk_label"], f"{r['tam_score']} ({r['tam_headroom']})", r["time_horizon"], num(r["entry_price"])]
                    })
                    st.dataframe(metrics_tbl, use_container_width=True, hide_index=True)
                t1, t2, t3 = st.columns(3)
                t1.markdown(f"**Thesis**\n\n{r['thesis_text']}")
                t2.markdown(f"**Anti-thesis**\n\n{r['anti_thesis_text']}")
                t3.markdown(f"**Variant perception**\n\n{r['variant_perception']}")
                st.markdown(f"**Scuttlebutt**: {r['scuttlebutt_reality']}")
                st.markdown(f"**Bear case**: {r['bear_text']}")
                st.markdown(f"**Sell rules**: {r['sell_rules_text']}")
                risk_df = pd.DataFrame({"Risk": ["Business", "Financial", "Valuation", "Governance", "Cycle"], "Score": [r["business_risk"], r["financial_risk"], r["valuation_risk"], r["governance_risk"], r["cycle_risk"]]})
                fig_risk = px.line_polar(
                    risk_df,
                    r="Score",
                    theta="Risk",
                    line_close=True,
                    title=f"{r['ticker']} risk matrix (1-5)",
                )
                fig_risk.update_traces(fill="toself")
                style_fig(fig_risk, height=360)
                st.plotly_chart(fig_risk, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
    
    with forensic_tab:
        st.markdown("<div class='section-title'>FORENSIC HEATMAP</div>", unsafe_allow_html=True)
        forensic_df = pd.DataFrame([
        {
            "Stock": r["ticker"],
            "CFO/PAT": r["metrics"].get("ocf_pat_ratio"),
            "D/E": r["metrics"].get("debt_to_equity"),
            "Promoter %": r["metrics"].get("insider_pct"),
            "Fraud Risk": r["fraud_risk_score"],
            "Forensic": r["forensic_score"],
        }
        for r in records
    ])
        st.dataframe(forensic_df, use_container_width=True, hide_index=True)

    with framework_tab:
        st.markdown("<div class='section-title'>FRAMEWORK REFERENCE</div>", unsafe_allow_html=True)
        st.markdown("Mayer 100x, Fisher scuttlebutt, Munger lollapalooza, Sleep SES, Weinstein stage, Graham/Marks/Dorsey/Lynch quality-risk-valuation overlays, plus TAM, risk matrix, reverse DCF proxy, conviction sizing, and sell-rule discipline.")

    with ses_tab:
        st.markdown("<div class='section-title'>SES TOP 10</div>", unsafe_allow_html=True)
        ses_df = pd.DataFrame([{"Company": r["ticker"], "SES": r["ses_score"], "Flywheel": r["flywheel_description"]} for r in sorted(records, key=lambda x: x["ses_score"], reverse=True)[:10]])
        st.dataframe(ses_df, use_container_width=True, hide_index=True)

    with hundred_tab:
        st.markdown("<div class='section-title'>100-BAGGER TOP 10</div>", unsafe_allow_html=True)
        hb_df = pd.DataFrame([{"Company": r["ticker"], "100x Prob": r["hundred_bagger_label"], "Timeline": r["time_horizon"], "3Y CAGR": r["three_year_cagr_forecast_text"], "5Y CAGR": r["five_year_cagr_forecast_text"], "TAM": r["tam_score"]} for r in sorted(records, key=lambda x: x["hundred_bagger_score"], reverse=True)[:10]])
        st.dataframe(hb_df, use_container_width=True, hide_index=True)

    with fisher_tab:
        st.markdown("<div class='section-title'>FISHER 15-POINT CHECKLIST</div>", unsafe_allow_html=True)
        fisher_df = pd.DataFrame([{"Company": r["ticker"], **r["fisher_checklist"]} for r in records])
        st.dataframe(fisher_df, use_container_width=True, hide_index=True)

    with lolla_tab:
        st.markdown("<div class='section-title'>LOLLAPALOOZA CANDIDATES</div>", unsafe_allow_html=True)
        lolla_df = pd.DataFrame([{"Company": r["ticker"], "Lolla": r["lollapalooza_score"], "Moat": r["moat_score"], "SES": r["ses_score"], "Alloc %": r["allocation_pct_normalized"]} for r in records if r["lollapalooza_score"] >= 7])
        st.dataframe(lolla_df, use_container_width=True, hide_index=True)

    with runway_tab:
        st.markdown("<div class='section-title'>REINVESTMENT RUNWAY</div>", unsafe_allow_html=True)
        runway_df = pd.DataFrame([{"Company": r["ticker"], "Runway years": r["runway_years_text"], "Incremental ROIC": r["incremental_roic_text"], "Compounding prob": r["compounding_probability"], "Score": r["reinvestment_score"]} for r in records])
        st.dataframe(runway_df, use_container_width=True, hide_index=True)

    with risk_tab:
        st.markdown("<div class='section-title'>S17–S24 RISK, BEAR CASE, TAM & EV/OCF</div>", unsafe_allow_html=True)
        risk_view = pd.DataFrame([{"Company": r["ticker"], "Business": r["business_risk"], "Financial": r["financial_risk"], "Valuation": r["valuation_risk"], "Governance": r["governance_risk"], "Cycle": r["cycle_risk"], "Bear price": r["bear_case_price"], "Downside": r["bear_case_downside"], "Conviction": r["conviction_score"], "Time Horizon": r["time_horizon"], "Variant": r["variant_perception"], "TAM": r["tam_summary"], "EV/OCF": r["ev_ocf_score"], "Reverse DCF": r["reverse_dcf_growth"], "Entry": r["entry_price"], "Sell Rules": r["sell_rules_text"]} for r in records])
        st.dataframe(risk_view, use_container_width=True, hide_index=True)

    with moat_tab:
        st.markdown("<div class='section-title'>MOAT DIRECTIONALITY</div>", unsafe_allow_html=True)
        moat_df = pd.DataFrame([{"Company": r["ticker"], "Moat type": r["moat_type"], "Direction": r["moat_direction"], "Score": r["moat_score"], "Market share trend": r["market_share_trend"], "Pricing trend": r["pricing_trend"]} for r in records])
        st.dataframe(moat_df, use_container_width=True, hide_index=True)

    report_payload = build_payload_for_report(records, feedback_name, feedback_email)
    html_path = render_html_report(report_payload, Path(__file__).resolve().parent / "output")
    st.download_button("Download HTML report", data=html_path.read_text(encoding="utf-8"), file_name=html_path.name, mime="text/html")

    footer_email = feedback_email if feedback_email else "Add your email in sidebar"
    st.markdown(f"<div class='foot'><strong>Disclaimer:</strong> {DISCLAIMER}<br><strong>Feedback:</strong> {feedback_name} | {footer_email}<br><strong>Page created:</strong> {asof_text()}</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()