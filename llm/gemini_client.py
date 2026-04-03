from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from core.config import DEFAULT_GEMINI_MODEL
from core.utils import clean_text

SYSTEM_PROMPT = """
You are a careful equity research assistant.
Use ONLY the supplied metrics, company description excerpt, and 3 recent headlines per stock.
Be concise. Do not invent facts. If data is missing, explicitly say so.
Classify business_type ONLY as Great, Good, or Gruesome.
Return ONLY valid minified JSON as an array. No markdown, no comments, no trailing text.
All strings must use double quotes and be properly escaped.
Keep every string short. Max 30 words for any single string field.
Schema per item:
{
  "ticker": "string",
  "business_type": "Great|Good|Gruesome",
  "moat_type": "string",
  "moat_direction": "Improving|Stable|Weakening|Unknown",
  "scuttlebutt_reality": "string",
  "scuttlebutt_warnings": ["string"],
  "thesis": ["string"],
  "anti_thesis": ["string"],
  "variant_perception": "string",
  "management_notes": ["string"],
  "sell_rules": ["string"],
  "flywheel_description": "string",
  "fraud_watch": ["string"],
  "tam_summary": "string",
  "edge_summary": "string",
  "confidence": "Low|Medium|High"
}
""".strip()




def _extract_json_text(text: str) -> str:
    text = clean_text(text).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return text


def _parse_json_array(text: str) -> List[Dict[str, Any]]:
    candidate = _extract_json_text(text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        repaired = candidate.replace("“", '"').replace("”", '"').replace("’", "'")
        repaired = re.sub(r"(?<!\)\n", " ", repaired)
        data = json.loads(repaired)
    if not isinstance(data, list):
        raise ValueError("Gemini JSON response was not a list.")
    return data


def _generate_once(client, model: str, snapshots: List[dict], system_instruction: str) -> str:
    from google.genai import types
    response = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            temperature=0.05,
            response_mime_type="application/json",
            max_output_tokens=2600,
            system_instruction=system_instruction,
        ),
        contents=json.dumps(snapshots, ensure_ascii=False, separators=(",", ":")),
    )
    return clean_text(getattr(response, "text", ""))
def _empty_item(ticker: str, error: str | None = None) -> Dict[str, Any]:
    suffix = f" Error: {error}" if error else ""
    return {
        "ticker": ticker,
        "business_type": "Good",
        "moat_type": "Unknown",
        "moat_direction": "Unknown",
        "scuttlebutt_reality": "AI layer skipped or unavailable.",
        "scuttlebutt_warnings": [f"AI unavailable.{suffix}".strip()],
        "thesis": [],
        "anti_thesis": [],
        "variant_perception": "Use rule-based output.",
        "management_notes": [],
        "sell_rules": [],
        "flywheel_description": "Not available.",
        "fraud_watch": [],
        "tam_summary": "Insufficient data.",
        "edge_summary": "No AI edge summary.",
        "confidence": "Low",
    }


def batch_empty_ai(tickers: List[str], error: str | None = None) -> Dict[str, Dict[str, Any]]:
    return {ticker: _empty_item(ticker, error) for ticker in tickers}


def call_gemini_batch(api_key: str, snapshots: List[dict], model: str = DEFAULT_GEMINI_MODEL) -> Dict[str, Dict[str, Any]]:
    from google import genai

    client = genai.Client(api_key=api_key)
    errors: list[str] = []
    prompts = [
        SYSTEM_PROMPT,
        SYSTEM_PROMPT + "\nDouble-check that the final character is ]. Return fewer words rather than invalid JSON.",
    ]
    data = None
    for prompt in prompts:
        try:
            text = _generate_once(client, model, snapshots, prompt)
            if not text:
                raise ValueError("Gemini returned an empty response.")
            data = _parse_json_array(text)
            break
        except Exception as exc:
            errors.append(str(exc))
    if data is None:
        raise ValueError(" | ".join(errors))
    out: Dict[str, Dict[str, Any]] = {}
    for item in data:
        if isinstance(item, dict) and item.get("ticker"):
            out[str(item["ticker"]).upper()] = item
    return out
