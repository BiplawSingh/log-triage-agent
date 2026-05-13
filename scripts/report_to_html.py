"""Convert a Log Triage Agent incident JSON report into a styled HTML file.

Usage:
  python scripts/report_to_html.py data/reports/incident_20260512T152156Z.json
  python scripts/report_to_html.py data/reports/incident_20260512T152156Z.json --output data/reports/report.html
"""

from __future__ import annotations

import argparse
import html
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _escape(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _parse_datetime(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def _format_timestamp(value: str) -> str:
    parsed = _parse_datetime(value)
    if parsed is None:
        return _escape(value)
    return _escape(parsed.astimezone(UTC).strftime("%b %d, %Y  %H:%M:%S UTC"))


def _severity_meta(severity: str) -> tuple[str, str, str]:
    """Return (css_class, label, icon_svg) for the given severity string."""
    s = severity.upper()
    if s == "P1":
        return (
            "sev-p1",
            "P1 — Critical",
            '<svg viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M8.485 2.495c.673-1.167 2.357-1.167 3.03 0l6.28 10.875c.673 1.167-.17 2.625-1.516 2.625H3.72c-1.347 0-2.189-1.458-1.515-2.625L8.485 2.495zM10 5a.75.75 0 01.75.75v3.5a.75.75 0 01-1.5 0v-3.5A.75.75 0 0110 5zm0 9a1 1 0 100-2 1 1 0 000 2z" clip-rule="evenodd"/></svg>',
        )
    if s == "P2":
        return (
            "sev-p2",
            "P2 — High",
            '<svg viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-8-5a.75.75 0 01.75.75v4.5a.75.75 0 01-1.5 0v-4.5A.75.75 0 0110 5zm0 10a1 1 0 100-2 1 1 0 000 2z" clip-rule="evenodd"/></svg>',
        )
    if s == "P3":
        return (
            "sev-p3",
            "P3 — Medium",
            '<svg viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.857-9.809a.75.75 0 00-1.214-.882l-3.483 4.79-1.88-1.88a.75.75 0 10-1.06 1.061l2.5 2.5a.75.75 0 001.137-.089l4-5.5z" clip-rule="evenodd"/></svg>',
        )
    return (
        "sev-default",
        severity or "Unknown",
        '<svg viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a.75.75 0 000 1.5h.253a.25.25 0 01.244.304l-.459 2.066A1.75 1.75 0 0010.747 15H11a.75.75 0 000-1.5h-.253a.25.25 0 01-.244-.304l.459-2.066A1.75 1.75 0 009.253 9H9z" clip-rule="evenodd"/></svg>',
    )


def _confidence_percent(hypothesis: dict[str, Any]) -> int:
    raw = hypothesis.get("confidence", 0)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0
    if value > 1:
        value = value / 100
    return max(0, min(100, round(value * 100)))


def _confidence_color(pct: int) -> str:
    if pct >= 80:
        return "conf-high"
    if pct >= 50:
        return "conf-mid"
    return "conf-low"


_SQL_PATTERN = re.compile(
    r"(SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|TRUNCATE|EXPLAIN|WITH|BEGIN|COMMIT|ROLLBACK)",
    re.IGNORECASE,
)

_STEP_KEYWORD_RE = re.compile(
    r"^(IMMEDIATE|SHORT[- ]TERM|MEDIUM[- ]TERM|POST[- ]INCIDENT|POST)\s*:",
    re.IGNORECASE,
)


def _format_step(text: str) -> str:
    """Bold the priority keyword (IMMEDIATE, POST-INCIDENT, etc.) if present."""
    m = _STEP_KEYWORD_RE.match(text)
    if m:
        keyword = m.group(0)  # e.g. "IMMEDIATE:"
        rest = text[m.end():]
        return f"<strong>{_escape(keyword)}</strong>{_escape(rest)}"
    return _escape(text)


def _strip_leading_number(text: str) -> str:
    """Remove a leading 'N.' or 'N) ' prefix that the LLM may have added."""
    return re.sub(r"^\s*\d+[.)]\s*", "", text, count=1)


def _list_items(items: list[Any], *, ordered: bool = False, highlight: bool = False) -> str:
    if not items:
        return '<p class="muted">None provided.</p>'
    tag = "ol" if ordered else "ul"
    rows_html: list[str] = []
    for item in items:
        if ordered:
            cleaned = _strip_leading_number(str(item))
            rows_html.append(f'<li class="step-item">{_format_step(cleaned)}</li>')
        else:
            rows_html.append(f'<li class="step-item">{_escape(item)}</li>')
    return f'<{tag} class="clean-list">\n' + "\n".join(rows_html) + f'\n</{tag}>'


def _evidence_list(items: list[Any], *, kind: str) -> str:
    """Render a supporting/refuting evidence list with colour-coded icons."""
    icon = (
        '<svg class="ev-icon ev-support" viewBox="0 0 16 16" fill="currentColor"><path d="M8 0a8 8 0 100 16A8 8 0 008 0zm3.78 6.237l-4.5 4.5a.75.75 0 01-1.06 0l-2-2a.75.75 0 111.06-1.06L6.75 9.147l3.97-3.97a.75.75 0 111.06 1.06z"/></svg>'
        if kind == "support"
        else '<svg class="ev-icon ev-refute" viewBox="0 0 16 16" fill="currentColor"><path d="M2.343 13.657A8 8 0 1113.657 2.343 8 8 0 012.343 13.657zM6.03 4.97a.75.75 0 00-1.06 1.06L6.94 8 4.97 9.97a.75.75 0 101.06 1.06L8 9.06l1.97 1.97a.75.75 0 101.06-1.06L9.06 8l1.97-1.97a.75.75 0 00-1.06-1.06L8 6.94 6.03 4.97z"/></svg>'
    )
    if not items:
        return '<p class="muted">None provided.</p>'
    rows = "\n".join(
        f'<li class="ev-item">{icon}<span>{_escape(item)}</span></li>'
        for item in items
    )
    return f'<ul class="ev-list">\n{rows}\n</ul>'


def _chips(items: list[Any]) -> str:
    if not items:
        return '<span class="muted">None</span>'
    return "\n".join(f'<span class="chip">{_escape(item)}</span>' for item in items)


def _timeline_rows(timeline: list[dict[str, Any]]) -> str:
    if not timeline:
        return '<p class="muted">No timeline entries provided.</p>'

    rows: list[str] = []
    for idx, row in enumerate(timeline):
        offset = _escape(row.get("offset") or row.get("time") or row.get("t") or "")
        timestamp = _format_timestamp(str(row.get("timestamp") or ""))
        description = _escape(
            row.get("description") or row.get("event") or row.get("text") or str(row)
        )
        first_class = " first" if idx == 0 else ""
        last_class = " last" if idx == len(timeline) - 1 else ""
        rows.append(
            f"""
            <div class="timeline-item{first_class}{last_class}">
              <div class="timeline-spine">
                <div class="timeline-dot"></div>
              </div>
              <div class="timeline-card">
                <div class="timeline-meta">
                  {"<span class='tl-offset'>" + offset + "</span>" if offset else ""}
                  <span class="tl-ts">{timestamp}</span>
                </div>
                <p class="tl-desc">{description}</p>
              </div>
            </div>"""
        )
    return "\n".join(rows)


def _hypothesis_card(title: str, hypothesis: dict[str, Any], *, primary: bool = False) -> str:
    pct = _confidence_percent(hypothesis)
    conf_cls = _confidence_color(pct)
    card_cls = "hyp-card primary-hyp" if primary else "hyp-card alt-hyp"
    badge = "PRIMARY ROOT CAUSE" if primary else "ALTERNATE HYPOTHESIS"
    badge_cls = "badge badge-primary" if primary else "badge badge-alt"
    supporting = _evidence_list(hypothesis.get("supporting_evidence") or [], kind="support")
    refuting = _evidence_list(hypothesis.get("refuting_evidence") or [], kind="refute")
    desc = _escape(hypothesis.get("description", ""))

    return f"""
    <div class="{card_cls}">
      <div class="hyp-header">
        <div>
          <span class="{badge_cls}">{badge}</span>
          <h2 class="hyp-title">{_escape(title)}</h2>
        </div>
        <div class="conf-badge {conf_cls}">
          <span class="conf-num">{pct}%</span>
          <span class="conf-label">confidence</span>
        </div>
      </div>
      <p class="hyp-desc">{desc}</p>
      <div class="conf-bar-wrap" role="progressbar" aria-valuenow="{pct}" aria-valuemin="0" aria-valuemax="100">
        <div class="conf-bar-track">
          <div class="conf-bar-fill {conf_cls}" style="--pct: {pct}%"></div>
        </div>
        <span class="conf-bar-label">{pct}% confidence</span>
      </div>
      <div class="evidence-grid">
        <div class="ev-col ev-col-support">
          <h3 class="ev-heading">
            <svg viewBox="0 0 16 16" fill="currentColor"><path d="M8 0a8 8 0 100 16A8 8 0 008 0zm3.78 6.237l-4.5 4.5a.75.75 0 01-1.06 0l-2-2a.75.75 0 111.06-1.06L6.75 9.147l3.97-3.97a.75.75 0 111.06 1.06z"/></svg>
            Supporting Evidence
          </h3>
          {supporting}
        </div>
        <div class="ev-col ev-col-refute">
          <h3 class="ev-heading">
            <svg viewBox="0 0 16 16" fill="currentColor"><path d="M2.343 13.657A8 8 0 1113.657 2.343 8 8 0 012.343 13.657zM6.03 4.97a.75.75 0 00-1.06 1.06L6.94 8 4.97 9.97a.75.75 0 101.06 1.06L8 9.06l1.97 1.97a.75.75 0 101.06-1.06L9.06 8l1.97-1.97a.75.75 0 00-1.06-1.06L8 6.94 6.03 4.97z"/></svg>
            Refuting Evidence
          </h3>
          {refuting}
        </div>
      </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------

def render_html(report: dict[str, Any]) -> str:
    incident_id = _escape(report.get("incident_id", "Incident Report"))
    severity = str(report.get("severity", "Unknown"))
    sev_class, sev_label, sev_icon = _severity_meta(severity)
    detected_at = _format_timestamp(str(report.get("detected_at", "")))
    primary = report.get("primary_hypothesis") or {}
    confidence = _confidence_percent(primary)
    conf_cls = _confidence_color(confidence)
    mttr = _escape(report.get("estimated_mttr_saved_mins", 0))
    alternates = report.get("alternate_hypotheses") or []
    alternate_cards = "\n".join(
        _hypothesis_card(f"Alternate Hypothesis {idx}", item)
        for idx, item in enumerate(alternates, start=1)
    )
    if not alternate_cards:
        alternate_cards = '<p class="muted">No alternate hypotheses provided.</p>'

    generated_at = datetime.now(UTC).strftime("%b %d, %Y %H:%M:%S UTC")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{incident_id} — Incident Report</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    /* ── Tokens ─────────────────────────────────────────────── */
    :root {{
      --bg:        #080e1a;
      --surface-0: #0d1525;
      --surface-1: #111d30;
      --surface-2: #162039;
      --surface-3: #1b2640;

      --text-hi:   #f0f4ff;
      --text-md:   #c8d0e0;
      --text-lo:   #7a8aa8;
      --border:    rgba(140, 160, 200, 0.14);
      --border-hi: rgba(140, 160, 200, 0.28);

      --blue:      #38bdf8;
      --violet:    #a78bfa;
      --green:     #34d399;
      --amber:     #fbbf24;
      --red:       #f87171;

      --shadow-sm: 0 2px 8px rgba(0,0,0,.30);
      --shadow-md: 0 8px 32px rgba(0,0,0,.40);
      --shadow-lg: 0 24px 80px rgba(0,0,0,.55);

      --radius-sm: 10px;
      --radius-md: 16px;
      --radius-lg: 24px;
      --radius-xl: 32px;

      font-size: 15px;
    }}

    /* ── Reset / Base ───────────────────────────────────────── */
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      font-family: "Inter", "Segoe UI", system-ui, sans-serif;
      font-feature-settings: "cv02","cv03","cv04","cv11";
      line-height: 1.65;
      color: var(--text-md);
      background-color: var(--bg);
      background-image:
        radial-gradient(ellipse 80% 50% at 10% 0%, rgba(56,189,248,.10) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 0%, rgba(167,139,250,.10) 0%, transparent 55%),
        radial-gradient(ellipse 50% 40% at 50% 100%, rgba(52,211,153,.06) 0%, transparent 60%);
      min-height: 100vh;
    }}

    a {{ color: var(--blue); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    p {{ margin: 0; }}
    svg {{ display: block; flex-shrink: 0; }}

    /* ── Layout ─────────────────────────────────────────────── */
    .page {{
      width: min(1260px, 100% - 32px);
      margin: 0 auto;
      padding: 40px 0 64px;
      display: grid;
      gap: 20px;
    }}

    /* ── Hero ───────────────────────────────────────────────── */
    .hero {{
      position: relative;
      overflow: hidden;
      padding: 36px 40px;
      border-radius: var(--radius-xl);
      border: 1px solid var(--border-hi);
      background: linear-gradient(140deg, var(--surface-1) 0%, var(--surface-0) 100%);
      box-shadow: var(--shadow-lg);
    }}

    .hero::before {{
      content: "";
      position: absolute;
      inset: 0;
      border-radius: inherit;
      background: linear-gradient(135deg, rgba(56,189,248,.06) 0%, rgba(167,139,250,.05) 100%);
      pointer-events: none;
    }}

    .hero-glow {{
      position: absolute;
      right: -120px; top: -120px;
      width: 420px; height: 420px;
      border-radius: 999px;
      background: radial-gradient(circle, rgba(56,189,248,.13) 0%, transparent 70%);
      pointer-events: none;
    }}

    .hero-inner {{ position: relative; }}

    .eyebrow {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
      padding: 4px 12px;
      border-radius: 999px;
      border: 1px solid rgba(56,189,248,.25);
      background: rgba(56,189,248,.08);
      color: var(--blue);
      font-size: 11px;
      font-weight: 800;
      letter-spacing: .16em;
      text-transform: uppercase;
    }}

    .eyebrow-dot {{
      width: 6px; height: 6px;
      border-radius: 999px;
      background: var(--blue);
      animation: pulse 2s ease-in-out infinite;
    }}

    @keyframes pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); box-shadow: 0 0 0 0 rgba(56,189,248,.5); }}
      50% {{ opacity: .8; transform: scale(1.15); box-shadow: 0 0 0 5px rgba(56,189,248,0); }}
    }}

    .hero-id {{
      font-size: clamp(26px, 4.5vw, 52px);
      font-weight: 900;
      letter-spacing: -.04em;
      color: var(--text-hi);
      line-height: 1.1;
      margin-bottom: 8px;
    }}

    .hero-sub {{
      color: var(--text-lo);
      font-size: 13px;
      margin-bottom: 28px;
    }}

    /* ── Stats row ──────────────────────────────────────────── */
    .stats-row {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
    }}

    .stat-card {{
      padding: 16px 18px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: rgba(8,14,26,.55);
      backdrop-filter: blur(6px);
    }}

    .stat-label {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: .1em;
      text-transform: uppercase;
      color: var(--text-lo);
      margin-bottom: 6px;
    }}

    .stat-value {{
      font-size: 16px;
      font-weight: 800;
      color: var(--text-hi);
    }}

    /* ── Severity badge ─────────────────────────────────────── */
    .sev-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 800;
      letter-spacing: .02em;
    }}

    .sev-badge svg {{ width: 14px; height: 14px; }}

    .sev-p1 {{ background: rgba(248,113,113,.14); color: #fca5a5; border: 1px solid rgba(248,113,113,.32); }}
    .sev-p2 {{ background: rgba(251,191,36,.14);  color: #fde68a; border: 1px solid rgba(251,191,36,.32); }}
    .sev-p3 {{ background: rgba(52,211,153,.14);  color: #6ee7b7; border: 1px solid rgba(52,211,153,.32); }}
    .sev-default {{ background: rgba(140,160,200,.14); color: var(--text-hi); border: 1px solid var(--border-hi); }}

    /* ── Confidence display ─────────────────────────────────── */
    .stat-conf {{
      display: flex;
      align-items: baseline;
      gap: 4px;
    }}

    .stat-conf .num {{ font-size: 22px; font-weight: 900; }}
    .stat-conf .unit {{ font-size: 12px; color: var(--text-lo); }}

    .conf-high .num {{ color: var(--green); }}
    .conf-mid  .num {{ color: var(--amber); }}
    .conf-low  .num {{ color: var(--red); }}

    /* ── Section panels ─────────────────────────────────────── */
    .panel {{
      padding: 24px;
      border-radius: var(--radius-lg);
      border: 1px solid var(--border);
      background: var(--surface-1);
      box-shadow: var(--shadow-md);
    }}

    .panel-title {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}

    .panel-title h2 {{
      font-size: 17px;
      font-weight: 800;
      letter-spacing: -.02em;
      color: var(--text-hi);
    }}

    .panel-title svg {{
      width: 20px; height: 20px;
      color: var(--blue);
      opacity: .85;
    }}

    /* ── Body grid ──────────────────────────────────────────── */
    .body-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.55fr) 340px;
      gap: 20px;
      align-items: start;
    }}

    .main-col {{ display: grid; gap: 20px; }}
    .side-col  {{ display: grid; gap: 20px; }}

    /* ── Hypothesis cards ───────────────────────────────────── */
    .hyp-card {{
      padding: 26px;
      border-radius: var(--radius-lg);
      border: 1px solid var(--border);
      background: var(--surface-1);
      box-shadow: var(--shadow-md);
    }}

    .primary-hyp {{
      border-color: rgba(56,189,248,.30);
      background: linear-gradient(160deg, rgba(56,189,248,.05) 0%, var(--surface-1) 40%);
    }}

    .alt-hyp {{
      padding: 20px;
      border-radius: var(--radius-md);
      background: var(--surface-2);
    }}

    .hyp-header {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 14px;
    }}

    .badge {{
      display: inline-block;
      margin-bottom: 6px;
      padding: 2px 9px;
      border-radius: 5px;
      font-size: 10px;
      font-weight: 800;
      letter-spacing: .12em;
      text-transform: uppercase;
    }}

    .badge-primary {{ background: rgba(56,189,248,.18); color: var(--blue); border: 1px solid rgba(56,189,248,.3); }}
    .badge-alt      {{ background: rgba(167,139,250,.14); color: var(--violet); border: 1px solid rgba(167,139,250,.28); }}

    .hyp-title {{
      font-size: 18px;
      font-weight: 800;
      letter-spacing: -.025em;
      color: var(--text-hi);
    }}

    .alt-hyp .hyp-title {{ font-size: 15px; }}

    .hyp-desc {{
      color: var(--text-md);
      font-size: 14.5px;
      line-height: 1.7;
      margin-bottom: 18px;
    }}

    /* Confidence badge (number in top-right) */
    .conf-badge {{
      flex: 0 0 auto;
      text-align: center;
      padding: 10px 14px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: rgba(8,14,26,.5);
      min-width: 72px;
    }}

    .conf-badge.conf-high {{ border-color: rgba(52,211,153,.30); }}
    .conf-badge.conf-mid  {{ border-color: rgba(251,191,36,.30); }}
    .conf-badge.conf-low  {{ border-color: rgba(248,113,113,.30); }}

    .conf-num {{
      display: block;
      font-size: 22px;
      font-weight: 900;
      letter-spacing: -.04em;
      color: var(--text-hi);
    }}

    .conf-badge.conf-high .conf-num {{ color: var(--green); }}
    .conf-badge.conf-mid  .conf-num {{ color: var(--amber); }}
    .conf-badge.conf-low  .conf-num {{ color: var(--red); }}

    .conf-label {{
      display: block;
      font-size: 9px;
      font-weight: 700;
      letter-spacing: .08em;
      text-transform: uppercase;
      color: var(--text-lo);
      margin-top: 2px;
    }}

    /* Animated confidence bar */
    .conf-bar-wrap {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 22px;
    }}

    .conf-bar-track {{
      flex: 1;
      height: 8px;
      border-radius: 999px;
      background: rgba(140,160,200,.12);
      overflow: hidden;
    }}

    .conf-bar-fill {{
      height: 100%;
      border-radius: inherit;
      width: 0;
      animation: fillBar .9s cubic-bezier(.22,1,.36,1) forwards;
      animation-delay: .2s;
    }}

    @keyframes fillBar {{
      from {{ width: 0; }}
      to   {{ width: var(--pct); }}
    }}

    .conf-bar-fill.conf-high {{ background: linear-gradient(90deg, #059669, var(--green)); }}
    .conf-bar-fill.conf-mid  {{ background: linear-gradient(90deg, #d97706, var(--amber)); }}
    .conf-bar-fill.conf-low  {{ background: linear-gradient(90deg, #dc2626, var(--red)); }}

    .conf-bar-label {{
      font-size: 11px;
      font-weight: 700;
      color: var(--text-lo);
      white-space: nowrap;
    }}

    /* ── Evidence lists ─────────────────────────────────────── */
    .evidence-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}

    .ev-col {{
      padding: 14px 16px;
      border-radius: var(--radius-sm);
    }}

    .ev-col-support {{ background: rgba(52,211,153,.05); border: 1px solid rgba(52,211,153,.15); }}
    .ev-col-refute  {{ background: rgba(248,113,113,.05); border: 1px solid rgba(248,113,113,.15); }}

    .ev-heading {{
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 11px;
      font-weight: 800;
      letter-spacing: .1em;
      text-transform: uppercase;
      margin-bottom: 10px;
    }}

    .ev-heading svg {{ width: 13px; height: 13px; }}
    .ev-col-support .ev-heading {{ color: var(--green); }}
    .ev-col-refute  .ev-heading {{ color: var(--red); }}

    .ev-list {{ list-style: none; display: grid; gap: 8px; }}

    .ev-item {{
      display: flex;
      align-items: flex-start;
      gap: 8px;
      font-size: 13px;
      color: var(--text-md);
      line-height: 1.55;
    }}

    .ev-icon {{ width: 14px; height: 14px; flex-shrink: 0; margin-top: 2px; }}
    .ev-support {{ color: var(--green); }}
    .ev-refute  {{ color: var(--red); }}

    /* ── Timeline ───────────────────────────────────────────── */
    .timeline-wrap {{ display: grid; gap: 0; }}

    .timeline-item {{
      display: grid;
      grid-template-columns: 32px 1fr;
      gap: 0 14px;
    }}

    .timeline-spine {{
      display: flex;
      flex-direction: column;
      align-items: center;
    }}

    .timeline-dot {{
      flex-shrink: 0;
      width: 14px; height: 14px;
      border-radius: 999px;
      background: var(--blue);
      border: 2px solid var(--bg);
      box-shadow: 0 0 0 3px rgba(56,189,248,.22);
      margin-top: 16px;
      z-index: 1;
    }}

    .timeline-item.first .timeline-dot {{ background: var(--green); box-shadow: 0 0 0 3px rgba(52,211,153,.22); }}
    .timeline-item.last  .timeline-dot {{ background: var(--red);   box-shadow: 0 0 0 3px rgba(248,113,113,.22); }}

    .timeline-spine::after {{
      content: "";
      flex: 1;
      width: 2px;
      background: linear-gradient(to bottom, rgba(56,189,248,.28), rgba(56,189,248,.06));
      margin-top: 4px;
    }}

    .timeline-item:last-child .timeline-spine::after {{ display: none; }}

    .timeline-card {{
      margin-bottom: 14px;
      padding: 14px 16px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--surface-2);
    }}

    .timeline-meta {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-bottom: 6px;
    }}

    .tl-offset {{
      padding: 1px 7px;
      border-radius: 5px;
      background: rgba(56,189,248,.14);
      color: var(--blue);
      font-family: "JetBrains Mono", monospace;
      font-size: 11px;
      font-weight: 600;
    }}

    .tl-ts {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: .05em;
      color: var(--text-lo);
    }}

    .tl-desc {{
      font-size: 13.5px;
      color: var(--text-md);
      line-height: 1.6;
    }}

    /* ── Resolution steps ───────────────────────────────────── */
    .clean-list {{
      list-style: none;
      display: grid;
      gap: 8px;
    }}

    .step-item {{
      display: flex;
      gap: 12px;
      padding: 12px 14px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--surface-2);
      font-size: 13.5px;
      color: var(--text-md);
      line-height: 1.6;
      counter-increment: steps;
    }}

    .step-item::before {{
      content: counter(steps);
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      width: 22px;
      height: 22px;
      border-radius: 6px;
      background: rgba(56,189,248,.14);
      border: 1px solid rgba(56,189,248,.24);
      color: var(--blue);
      font-size: 11px;
      font-weight: 800;
      margin-top: 1px;
    }}

    ol.clean-list {{ counter-reset: steps; }}

    ul.clean-list .step-item::before {{ display: none; }}
    ul.clean-list .step-item {{ padding-left: 16px; border-left: 3px solid rgba(56,189,248,.25); border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }}

    /* ── Chips ──────────────────────────────────────────────── */
    .chip-wrap {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}

    .chip {{
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      color: #bfdbfe;
      background: rgba(59,130,246,.12);
      border: 1px solid rgba(96,165,250,.22);
      letter-spacing: .01em;
    }}

    /* ── Sidebar panels ─────────────────────────────────────── */
    .side-panel {{
      padding: 18px 20px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: var(--surface-1);
      box-shadow: var(--shadow-sm);
    }}

    .side-panel .panel-title {{ margin-bottom: 14px; padding-bottom: 10px; }}
    .side-panel .panel-title h2 {{ font-size: 14px; }}
    .side-panel .panel-title svg {{ width: 16px; height: 16px; }}

    .escalation-box {{
      padding: 12px 14px;
      border-radius: var(--radius-sm);
      border: 1px solid rgba(251,191,36,.22);
      background: rgba(251,191,36,.05);
      color: var(--text-md);
      font-size: 13.5px;
      line-height: 1.6;
    }}

    /* ── Agent reasoning ────────────────────────────────────── */
    .reasoning-list {{ list-style: none; display: grid; gap: 6px; }}

    .reasoning-list li {{
      display: flex;
      align-items: flex-start;
      gap: 10px;
      font-size: 12.5px;
      color: var(--text-md);
      line-height: 1.55;
      counter-increment: reasoning;
    }}

    .reasoning-list li::before {{
      content: counter(reasoning);
      flex-shrink: 0;
      width: 18px;
      height: 18px;
      border-radius: 5px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: rgba(167,139,250,.14);
      border: 1px solid rgba(167,139,250,.24);
      color: var(--violet);
      font-size: 10px;
      font-weight: 800;
      margin-top: 1px;
    }}

    ol.reasoning-list {{ counter-reset: reasoning; }}

    /* ── Muted ──────────────────────────────────────────────── */
    .muted {{ color: var(--text-lo); font-size: 13px; }}

    /* ── Footer ─────────────────────────────────────────────── */
    .footer {{
      text-align: center;
      padding: 16px;
      color: var(--text-lo);
      font-size: 12px;
    }}

    .footer span {{ opacity: .5; margin: 0 6px; }}

    /* ── Section divider label ──────────────────────────────── */
    .section-label {{
      font-size: 11px;
      font-weight: 800;
      letter-spacing: .14em;
      text-transform: uppercase;
      color: var(--text-lo);
      margin-bottom: -8px;
    }}

    /* ── Responsive ─────────────────────────────────────────── */
    @media (max-width: 960px) {{
      .body-grid {{ grid-template-columns: 1fr; }}
      .side-col  {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .stats-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .evidence-grid {{ grid-template-columns: 1fr; }}
    }}

    @media (max-width: 600px) {{
      .hero {{ padding: 22px; border-radius: var(--radius-lg); }}
      .stats-row, .side-col {{ grid-template-columns: 1fr; }}
      .hyp-header {{ flex-direction: column; }}
    }}

    /* ── Print ──────────────────────────────────────────────── */
    @media print {{
      body {{ background: #fff; color: #111; }}
      .hero, .panel, .hyp-card, .side-panel, .timeline-card, .stat-card {{ box-shadow: none; }}
      .conf-bar-fill {{ animation: none; width: var(--pct); }}
    }}
  </style>
</head>
<body>
<main class="page">

  <!-- ── Hero ──────────────────────────────────────────────────── -->
  <header class="hero">
    <div class="hero-glow"></div>
    <div class="hero-inner">
      <div class="eyebrow">
        <span class="eyebrow-dot"></span>
        Log Triage Agent &mdash; Incident Report
      </div>
      <h1 class="hero-id">{incident_id}</h1>
      <p class="hero-sub">Generated {generated_at}</p>

      <div class="stats-row">
        <div class="stat-card">
          <div class="stat-label">Severity</div>
          <div class="stat-value">
            <span class="sev-badge {sev_class}">{sev_icon}{sev_label}</span>
          </div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Detected At</div>
          <div class="stat-value" style="font-size:13px;">{detected_at}</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Primary Confidence</div>
          <div class="stat-value">
            <div class="stat-conf {conf_cls}">
              <span class="num">{confidence}</span>
              <span class="unit">%</span>
            </div>
          </div>
        </div>
        <div class="stat-card">
          <div class="stat-label">MTTR Saved</div>
          <div class="stat-value">{mttr} <span style="font-size:13px;font-weight:500;color:var(--text-lo)">min</span></div>
        </div>
      </div>
    </div>
  </header>

  <!-- ── Body ──────────────────────────────────────────────────── -->
  <div class="body-grid">

    <!-- Main column -->
    <div class="main-col">

      <!-- Primary Hypothesis -->
      {_hypothesis_card("Primary Root Cause", primary, primary=True)}

      <!-- Timeline -->
      <div class="panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm.75-13a.75.75 0 00-1.5 0v5c0 .414.336.75.75.75h4a.75.75 0 000-1.5h-3.25V5z" clip-rule="evenodd"/>
          </svg>
          <h2>Incident Timeline</h2>
        </div>
        <div class="timeline-wrap">
          {_timeline_rows(report.get("timeline") or [])}
        </div>
      </div>

      <!-- Resolution Steps -->
      <div class="panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path fill-rule="evenodd" d="M16.704 4.153a.75.75 0 01.143 1.052l-8 10.5a.75.75 0 01-1.127.075l-4.5-4.5a.75.75 0 011.06-1.06l3.894 3.893 7.48-9.817a.75.75 0 011.05-.143z" clip-rule="evenodd"/>
          </svg>
          <h2>Resolution Steps</h2>
        </div>
        {_list_items(report.get("resolution_steps") or [], ordered=True)}
      </div>

      <!-- Alternate Hypotheses -->
      <div class="panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path d="M11.983 1.907a.75.75 0 00-1.292-.657l-8.5 9.5A.75.75 0 002.75 12h6.572l-1.305 6.093a.75.75 0 001.292.657l8.5-9.5A.75.75 0 0017.25 8h-6.572l1.305-6.093z"/>
          </svg>
          <h2>Alternate Hypotheses</h2>
        </div>
        <div style="display:grid;gap:14px;">
          {alternate_cards}
        </div>
      </div>

    </div><!-- /main-col -->

    <!-- Sidebar -->
    <aside class="side-col">

      <div class="side-panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path fill-rule="evenodd" d="M9.674 2.075a.75.75 0 01.652 0l7 3.5A.75.75 0 0118 6.175V14a.75.75 0 01-.424.671l-7 3.5a.75.75 0 01-.652 0l-7-3.5A.75.75 0 012 14V6.175a.75.75 0 01.424-.671l7-3.429zM10 4.085l-5.5 2.681V13.5l5.5 2.751 5.5-2.751V6.766L10 4.085z" clip-rule="evenodd"/>
          </svg>
          <h2>Affected Services</h2>
        </div>
        <div class="chip-wrap">{_chips(report.get("affected_services") or [])}</div>
      </div>

      <div class="side-panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path d="M10 2a6 6 0 00-6 6v3.586l-.707.707A1 1 0 004 14h12a1 1 0 00.707-1.707L16 11.586V8a6 6 0 00-6-6zm0 16a3 3 0 01-3-3h6a3 3 0 01-3 3z"/>
          </svg>
          <h2>Escalation</h2>
        </div>
        <div class="escalation-box">{_escape(report.get("escalate_to") or "No escalation owner provided.")}</div>
      </div>

      <div class="side-panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path fill-rule="evenodd" d="M6.28 5.22a.75.75 0 00-1.06 1.06L8.94 10l-3.72 3.72a.75.75 0 101.06 1.06L10 11.06l3.72 3.72a.75.75 0 101.06-1.06L11.06 10l3.72-3.72a.75.75 0 00-1.06-1.06L10 8.94 6.28 5.22z" clip-rule="evenodd"/>
          </svg>
          <h2>Tools Called</h2>
        </div>
        <div class="chip-wrap">{_chips(report.get("tools_called") or [])}</div>
      </div>

      <div class="side-panel">
        <div class="panel-title">
          <svg viewBox="0 0 20 20" fill="currentColor">
            <path fill-rule="evenodd" d="M4.25 2A2.25 2.25 0 002 4.25v11.5A2.25 2.25 0 004.25 18h11.5A2.25 2.25 0 0018 15.75V4.25A2.25 2.25 0 0015.75 2H4.25zm4.03 6.28a.75.75 0 00-1.06-1.06L5 9.44l-.22-.22a.75.75 0 00-1.06 1.06l.75.75a.75.75 0 001.06 0l2.5-2.75zm4.44-.06a.75.75 0 010 1.06l-2.5 2.5a.75.75 0 01-1.06 0L8.5 11.06a.75.75 0 011.06-1.06l.47.47 1.97-1.97a.75.75 0 011.06 0l.63-.28z" clip-rule="evenodd"/>
          </svg>
          <h2>Agent Reasoning</h2>
        </div>
        <ol class="reasoning-list">
          {"".join(f"<li>{_escape(s)}</li>" for s in (report.get("agent_reasoning_steps") or []))}
        </ol>
      </div>

    </aside>
  </div><!-- /body-grid -->

  <footer class="footer">
    <span style="opacity:.4">&#9679;</span>
    {incident_id}
    <span>&#183;</span>
    Report generated by Log Triage Agent
    <span>&#183;</span>
    {generated_at}
    <span style="opacity:.4">&#9679;</span>
  </footer>

</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert incident JSON report to styled HTML.")
    parser.add_argument("report_json", type=Path, help="Path to incident_*.json")
    parser.add_argument("--output", "-o", type=Path, help="Output HTML path (defaults to same name with .html)")
    args = parser.parse_args()

    input_path = args.report_json
    output_path = args.output or input_path.with_suffix(".html")

    with input_path.open(encoding="utf-8") as f:
        report = json.load(f)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(report), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()