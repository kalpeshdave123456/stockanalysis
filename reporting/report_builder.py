from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from jinja2 import Environment, FileSystemLoader, select_autoescape

from core.config import DISCLAIMER
from core.utils import asof_text, timestamp_slug


def render_html_report(payload: Dict[str, Any], output_dir: str | Path) -> Path:
    templates_dir = Path(__file__).resolve().parents[1] / "templates"
    env = Environment(loader=FileSystemLoader(templates_dir), autoescape=select_autoescape(["html", "xml"]))
    template = env.get_template("report.html")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    file_path = output_path / f"equity_research_{timestamp_slug()}.html"
    html = template.render(generated_at=asof_text(), disclaimer=DISCLAIMER, **payload)
    file_path.write_text(html, encoding="utf-8")
    return file_path
