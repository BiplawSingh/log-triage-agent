"""Structure agent output → Pydantic, render CLI, optional QuickSight publish (Phase 5)."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

import boto3

from bedrock_models import MODEL_ID
from schemas import Hypothesis, RootCauseReport

_JSON_BLOCK = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _bedrock_runtime_client():
    region = os.environ["AWS_REGION"]
    kwargs: dict[str, str] = {
        "region_name": region,
        "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
    }
    tok = os.environ.get("AWS_SESSION_TOKEN")
    if tok:
        kwargs["aws_session_token"] = tok
    return boto3.client("bedrock-runtime", **kwargs)


def _invoke_claude_json(system: str, user: str, max_tokens: int = 8192) -> str:
    client = _bedrock_runtime_client()
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": [{"type": "text", "text": user}]}],
        "temperature": 0.1,
    }
    resp = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    payload = json.loads(resp["body"].read())
    blocks = payload.get("content") or []
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse first JSON object from model output (handles fenced blocks)."""
    text = text.strip()
    m = _JSON_BLOCK.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response")
    return json.loads(text[start : end + 1])


def structure_output(raw_agent_text: str) -> RootCauseReport:
    """
    Normalize free-form triage text into RootCauseReport using Claude on Bedrock (bedrock-runtime).
    """
    schema_hint = RootCauseReport.model_json_schema()
    system = """You extract structured incident data from an SRE triage transcript.
Return ONLY a single JSON object (no prose) matching this JSON Schema shape:

Keys required:
- incident_id: string (e.g. INC-20250508-0342)
- detected_at: ISO-8601 datetime string UTC
- severity: one of P1, P2, P3
- affected_services: list of strings
- primary_hypothesis: { description, confidence 0-1, supporting_evidence[], refuting_evidence[] }
- alternate_hypotheses: list of hypothesis objects (can be empty)
- timeline: list of objects with at least "offset" (e.g. "+00:00") and "description"
- resolution_steps: list of strings (actionable)
- escalate_to: string or null
- estimated_mttr_saved_mins: integer >= 0
- agent_reasoning_steps: short bullet-like strings distilled from reasoning (can be empty)
- tools_called: tool names inferred from transcript if listed (can be empty)

Use evidence from ROOT CAUSE, CONFIDENCE, EVIDENCE, TOOLS_USED sections when present."""

    user = (
        "JSON Schema (reference):\n"
        + json.dumps(schema_hint, indent=2)[:12000]
        + "\n\n--- TRANSCRIPT ---\n"
        + raw_agent_text[:100000]
    )

    raw = _invoke_claude_json(system, user)
    data = _extract_json_object(raw)
    return RootCauseReport.model_validate(data)


def _confidence_bar(confidence: float, width: int = 10) -> str:
    c = max(0.0, min(1.0, confidence))
    filled = int(round(c * width))
    return "█" * filled + "░" * (width - filled)


def _severity_style_rich(severity: str) -> str:
    return {"P1": "red", "P2": "yellow", "P3": "cyan"}.get(severity, "white")


def _severity_ansi(severity: str) -> tuple[str, str]:
    colors = {"P1": "\033[91m", "P2": "\033[93m", "P3": "\033[96m"}
    return colors.get(severity, "\033[97m"), "\033[0m"


def _timeline_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    off = str(row.get("offset") or row.get("time") or row.get("t") or "")
    m = re.match(r"\+(\d+):(\d+)", off.strip())
    if m:
        return (int(m.group(1)) * 60 + int(m.group(2)), off)
    return (999_999, off)


def render_report(report: RootCauseReport) -> str:
    """Rich terminal report if `rich` is installed; otherwise plain ANSI."""
    try:
        import io

        from rich.console import Console
        from rich.text import Text

        buf = io.StringIO()
        con = Console(file=buf, force_terminal=True, width=100)

        ts = report.detected_at.astimezone(UTC).strftime("%H:%M:%S UTC")
        header = Text()
        header.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n", style="dim")
        header.append("  INCIDENT REPORT  ", style="bold")
        header.append(report.incident_id, style="bold cyan")
        header.append("  [", style="dim")
        header.append(report.severity, style=f"bold {_severity_style_rich(report.severity)}")
        header.append(f"]  {ts}\n", style="dim")
        header.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", style="dim")
        con.print(header)

        prim = report.primary_hypothesis
        pct = int(round(prim.confidence * 100))
        con.print("\n[bold]PRIMARY ROOT CAUSE[/bold]")
        con.print(f"  {prim.description}")
        bar = _confidence_bar(prim.confidence)
        con.print(f"  Confidence  [magenta]{bar}[/magenta]  [bold green]{pct}%[/bold green]")

        con.print("\n[bold]EVIDENCE[/bold]")
        for line in prim.supporting_evidence:
            con.print(f"  [dim]•[/dim] [dim]{line}[/dim]")

        con.print("\n[bold]TIMELINE[/bold]")
        for row in sorted(report.timeline, key=_timeline_sort_key):
            off = str(row.get("offset") or row.get("time") or row.get("t") or "")
            desc = str(row.get("description") or row.get("event") or row.get("text") or row)
            con.print(f"  [cyan]{off:>6}[/cyan]  {desc}")

        con.print("\n[bold]RESOLUTION STEPS[/bold]")
        for i, step in enumerate(report.resolution_steps, start=1):
            con.print(f"  {i}. {step}")

        if report.escalate_to:
            con.print(f"\n[bold yellow]Escalate to:[/bold yellow] {report.escalate_to}")

        con.print(
            f"\n[dim]  ⏱  Estimated MTTR saved: {report.estimated_mttr_saved_mins} minutes vs manual triage[/dim]"
        )
        con.print("[dim]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/dim]\n")

        return buf.getvalue()

    except ImportError:
        return _render_report_plain_ansi(report)


def _render_report_plain_ansi(report: RootCauseReport) -> str:
    pfx, sfx = _severity_ansi(report.severity)
    dim, rst = "\033[2m", "\033[0m"
    bar = _confidence_bar(report.primary_hypothesis.confidence)
    pct = int(round(report.primary_hypothesis.confidence * 100))
    ts = report.detected_at.astimezone(UTC).strftime("%H:%M:%S UTC")

    lines: list[str] = [
        f"{dim}{'━' * 53}{rst}",
        f"  INCIDENT REPORT  {report.incident_id}  {pfx}[{report.severity}]{sfx}  {dim}{ts}{rst}",
        f"{dim}{'━' * 53}{rst}",
        "",
        "\033[1mPRIMARY ROOT CAUSE\033[0m",
        f"  {report.primary_hypothesis.description}",
        f"  Confidence  {bar}  {pct}%",
        "",
        "\033[1mEVIDENCE\033[0m",
    ]
    for line in report.primary_hypothesis.supporting_evidence:
        lines.append(f"  {dim}• {line}{rst}")

    lines.append("")
    lines.append("\033[1mTIMELINE\033[0m")

    for row in sorted(report.timeline, key=_timeline_sort_key):
        off = str(row.get("offset") or row.get("time") or row.get("t") or "")
        desc = str(row.get("description") or row.get("event") or row.get("text") or row)
        lines.append(f"  {off:>6}  {desc}")

    lines.append("")
    lines.append("\033[1mRESOLUTION STEPS\033[0m")
    for i, step in enumerate(report.resolution_steps, start=1):
        lines.append(f"  {i}. {step}")
    if report.escalate_to:
        lines.append("")
        lines.append(f"Escalate to: {report.escalate_to}")

    lines.append("")
    lines.append(
        f"{dim}  ⏱  Estimated MTTR saved: {report.estimated_mttr_saved_mins} minutes vs manual triage{rst}"
    )
    lines.append(f"{dim}{'━' * 53}{rst}")
    lines.append("")
    return "\n".join(lines)


def publish_to_quicksight(report: RootCauseReport) -> str:
    """
    Upload report as JSONL row to QUICKSIGHT_S3_BUCKET, then refresh QUICKSIGHT_DATASET_ID.
    Returns ingestion ARN from create_ingestion.
    """
    bucket = os.environ["QUICKSIGHT_S3_BUCKET"]
    dataset_id = os.environ["QUICKSIGHT_DATASET_ID"]
    account_id = os.environ["QUICKSIGHT_ACCOUNT_ID"]
    region = os.environ["AWS_REGION"]

    session_kw: dict[str, str] = {
        "region_name": region,
        "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
    }
    tok = os.environ.get("AWS_SESSION_TOKEN")
    if tok:
        session_kw["aws_session_token"] = tok

    s3 = boto3.client("s3", **session_kw)
    qs = boto3.client("quicksight", **session_kw)

    key = f"incidents/{report.incident_id}.jsonl"
    line = report.model_dump_json() + "\n"
    s3.put_object(Bucket=bucket, Key=key, Body=line.encode("utf-8"), ContentType="application/json")

    ingestion_id = str(uuid.uuid4())
    resp = qs.create_ingestion(
        AwsAccountId=account_id,
        DataSetId=dataset_id,
        IngestionId=ingestion_id,
        IngestionType="FULL_REFRESH",
    )
    # Response uses 'Arn' for the ingestion resource
    return str(resp.get("Arn") or resp.get("IngestionArn") or ingestion_id)


def report_to_serializable(report: RootCauseReport) -> dict[str, Any]:
    """JSON-friendly dict (ISO timestamps)."""
    return json.loads(report.model_dump_json())


def heuristic_report_from_agent_text(
    raw: str, severity: Literal["P1", "P2", "P3"] | str = "P2"
) -> RootCauseReport:
    """Minimal fallback when Bedrock structuring is unavailable."""

    def _grab(label: str) -> str | None:
        pat = re.compile(rf"{re.escape(label)}\s*[:\u2014]\s*(.+)", re.I | re.M)
        m = pat.search(raw)
        return m.group(1).strip() if m else None

    rc = _grab("ROOT CAUSE") or "See raw triage transcript (structuring fallback)."
    conf_s = _grab("CONFIDENCE") or "0.5"
    conf_m = re.search(r"([\d.]+)", conf_s)
    conf = float(conf_m.group(1)) if conf_m else 0.5

    evid_block = _grab("EVIDENCE") or ""
    evid = [ln.strip()[1:].strip() if ln.strip().startswith(("•", "-", "*")) else ln.strip()
            for ln in evid_block.splitlines() if ln.strip()]
    if not evid:
        evid = [raw[:280] + "..."]

    now = datetime.now(tz=UTC)
    hypo = Hypothesis(description=rc, confidence=conf, supporting_evidence=evid[:12], refuting_evidence=[])

    if severity not in ("P1", "P2", "P3"):
        severity = "P2"

    return RootCauseReport(
        incident_id=f"INC-{now.strftime('%Y%m%d-%H%M%S')}",
        detected_at=now,
        severity=severity,  # type: ignore[arg-type]
        affected_services=[],
        primary_hypothesis=hypo,
        alternate_hypotheses=[],
        timeline=[{"offset": "+00:00", "description": "See agent transcript for chronology"}],
        resolution_steps=["Review metrics and traces from triage transcript", "Apply service-specific runbooks"],
        escalate_to=None,
        estimated_mttr_saved_mins=15,
        agent_reasoning_steps=[],
        tools_called=[],
    )