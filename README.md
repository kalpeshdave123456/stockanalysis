# Equity Research Studio - Framework Edition

A GitHub-ready Streamlit app for framework-based stock analysis using free market data plus an optional Gemini API key.

## What this version includes

- Sidebar instructions for how users can get their own Gemini API key
- Up to 20 stocks at once
- S0 100x multibagger screen
- S0b scuttlebutt layer
- S0c fraud / operator watch
- S8 peer comparison
- S9 thesis vs anti-thesis
- S10 return forecast (3Y and 5Y)
- Master scorecard with portfolio allocation
- Top-20 deep dive
- Forensic heatmap
- Fisher 15-point checklist
- Lollapalooza candidates
- Reinvestment runway and moat directionality
- Single downloadable HTML report named `equity_research_YYYYMMDD_HHMM.html`
- Optional PMS CSV upload (`stock,fund,allocation_pct`)

## Deployment on Streamlit Community Cloud

1. Upload this folder to GitHub.
2. In Streamlit Community Cloud, select the repo and branch.
3. Set the main file path to `app.py`.
4. Deploy.

## Required files

- `app.py`
- `requirements.txt`
- all package folders in this repo

## Notes on data quality

This build uses free data (`yfinance`) and heuristic scoring. Some fields such as promoter pledge, auditor exits, Beneish inputs, or PMS holdings are not reliably available from free feeds, so the app uses headline proxies and/or optional CSV upload for some sections.

## PMS CSV format

```csv
stock,fund,allocation_pct
TCS.NS,Example PMS,6.2
RELIANCE.NS,Example PMS,4.1
```

## Local run (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```
