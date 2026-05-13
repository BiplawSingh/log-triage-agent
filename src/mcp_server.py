"""
MCP (Model Context Protocol) server for the Log Triage Agent.

Exposes the project's observability tools, data resources, and triage prompt
templates via the MCP standard so any MCP-compatible client (Claude Desktop,
Cursor, VS Code Copilot, etc.) can connect and use them.

Run with stdio transport (default):
    python src/mcp_server.py
    # or
    fastmcp run src/mcp_server.py:mcp

Run with HTTP transport:
    fastmcp run src/mcp_server.py:mcp --transport http --port 8000
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Path setup — ensure src/ and project root are importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
_DATA = _PROJECT_ROOT / "data"
_REPORTS = _DATA / "reports"

for _p in (_SRC, _PROJECT_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

load_dotenv()

# ---------------------------------------------------------------------------
# FastMCP server instance
# ---------------------------------------------------------------------------
mcp = FastMCP(
    name="LogTriageAgent",
    instructions=(
        "You are an SRE copilot connected to the Log Triage Agent's "
        "observability toolkit. Use the provided tools to search logs, "
        "retrieve metrics, correlate distributed traces, and run anomaly "
        "detection. Resources expose the latest incident reports and raw "
        "data files. Use the triage prompt to kick off a full investigation."
    ),
)


# ═══════════════════════════════════════════════════════════════════════════
#  TOOLS — wrapping the existing agent.py functions
# ═══════════════════════════════════════════════════════════════════════════


@mcp.tool(
    tags={"observability", "search", "logs"},
    annotations={
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
def search_logs(
    query: Annotated[str, "Natural-language query to semantic-search over 1-minute log windows"],
    k: Annotated[int, "Number of top results to return (1–20)"] = 8,
) -> str:
    """Semantic search over ingested production logs using Titan Embeddings + FAISS.

    Each result is a 1-minute aggregated log window with error counts, p95 latency,
    and infrastructure metrics (heap, CPU, circuit breaker state, DB connections).
    Results are ranked by L2 distance (lower is better).
    """
    import ingestor as _ing

    k = max(1, min(k, 20))
    hits = _ing.search_similar(query, k=k)
    return json.dumps(hits, ensure_ascii=False, indent=2)


@mcp.tool(
    tags={"observability", "metrics"},
    annotations={
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
def get_metrics(
    service: Annotated[str, "Service name, e.g. 'auth-service', 'payment-api', 'user-db', 'api-gateway'"],
    window: Annotated[str, "UTC minute range as 'HH:MM-HH:MM' (inclusive), e.g. '10:25-10:35'"],
) -> str:
    """Retrieve metric snapshots for a service within a UTC time window.

    Returns system metrics (CPU, heap, GC, circuit breaker), DB metrics
    (connections, waiting queries, deadlocks), and queue metrics
    (backlog, consumer count, publish/consume rates).
    """
    import agent as _agent

    # Reuse the existing agent tool implementation directly
    return _agent.get_metrics(service, window)


@mcp.tool(
    tags={"observability", "tracing"},
    annotations={
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
def correlate_events(
    trace_id: Annotated[str, "Distributed trace ID (e.g. 'tr-a1b2c3d4e5f6') to look up across services"],
) -> str:
    """Fetch all application log lines sharing a distributed trace ID, sorted by timestamp.

    Use this to stitch cross-service request flows and pinpoint where failures
    cascade (e.g. user-db → payment-api → api-gateway).
    """
    import ingestor as _ing

    hits = [dict(ln) for ln in _ing.all_logs if str(ln.get("trace_id")) == trace_id]
    hits.sort(key=lambda x: str(x.get("timestamp", "")))
    return json.dumps(hits, ensure_ascii=False, indent=2)


@mcp.tool(
    tags={"observability", "detection"},
    annotations={
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
def detect_anomalies() -> str:
    """Run the rule-based anomaly detector over currently ingested logs and metrics.

    Returns a structured report with detected anomalies (ERROR_SPIKE, HIGH_LATENCY,
    HEAP_PRESSURE, CIRCUIT_OPEN, DB_EXHAUSTION, QUEUE_BACKLOG), each annotated with
    severity (P1/P2/P3), service, minute window, and sample error messages.
    """
    import detector as _det
    import ingestor as _ing

    metrics_path = _DATA / "metrics.jsonl"
    metrics_rows: list[dict] = []
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metrics_rows.append(json.loads(line))

    report = _det.detect(_ing.all_logs, metrics_rows)
    return json.dumps(
        {
            "summary": report.summary,
            "earliest_anomaly_time": report.earliest_anomaly_time,
            "affected_services": report.affected_services,
            "anomaly_count": len(report.anomalies),
            "anomalies": report.anomalies,
        },
        ensure_ascii=False,
        indent=2,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  RESOURCES — expose incident reports and data files
# ═══════════════════════════════════════════════════════════════════════════


@mcp.resource(
    "triage://reports/latest",
    name="LatestIncidentReport",
    description="The most recent structured incident report (JSON) produced by the triage agent.",
    mime_type="application/json",
    tags={"reports"},
)
def latest_incident_report() -> str:
    """Return the most recently generated incident report JSON."""
    if not _REPORTS.is_dir():
        return json.dumps({"error": "No reports directory found. Run the pipeline first."})
    reports = sorted(_REPORTS.glob("incident_*.json"), reverse=True)
    if not reports:
        return json.dumps({"error": "No incident reports found. Run the pipeline first."})
    return reports[0].read_text(encoding="utf-8")


@mcp.resource(
    "triage://reports/{report_name}",
    name="IncidentReportByName",
    description="Fetch a specific incident report by filename (without extension).",
    mime_type="application/json",
    tags={"reports"},
)
def incident_report_by_name(report_name: str) -> str:
    """Return a specific incident report by its filename stem."""
    path = _REPORTS / f"{report_name}.json"
    if not path.is_file():
        return json.dumps({"error": f"Report '{report_name}' not found."})
    return path.read_text(encoding="utf-8")


@mcp.resource(
    "triage://data/services",
    name="AvailableServices",
    description="List of services present in the currently ingested log data.",
    mime_type="application/json",
    tags={"data"},
)
def available_services() -> str:
    """Return the list of distinct services in the ingested logs."""
    import ingestor as _ing

    services = sorted({str(ln.get("service")) for ln in _ing.all_logs if ln.get("service")})
    return json.dumps({"services": services, "count": len(services)}, indent=2)


@mcp.resource(
    "triage://data/summary",
    name="DataSummary",
    description="High-level statistics about the currently ingested log and metric data.",
    mime_type="application/json",
    tags={"data"},
)
def data_summary() -> str:
    """Return summary statistics of the ingested data."""
    import ingestor as _ing

    logs = _ing.all_logs
    services = sorted({str(ln.get("service")) for ln in logs if ln.get("service")})
    levels = {}
    for ln in logs:
        lvl = str(ln.get("level", "UNKNOWN"))
        levels[lvl] = levels.get(lvl, 0) + 1

    metrics_count = 0
    metrics_path = _DATA / "metrics.jsonl"
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as f:
            metrics_count = sum(1 for line in f if line.strip())

    return json.dumps(
        {
            "total_log_lines": len(logs),
            "total_metric_rows": metrics_count,
            "services": services,
            "log_levels": levels,
            "faiss_index_vectors": _ing.index.ntotal if _ing.index else 0,
        },
        indent=2,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  PROMPTS — reusable triage prompt templates
# ═══════════════════════════════════════════════════════════════════════════


@mcp.prompt(
    name="triage_incident",
    description=(
        "Generate the full SRE triage investigation prompt. "
        "Instructs the LLM to systematically use observability tools "
        "to find root cause, build an evidence-backed timeline, and "
        "produce a structured incident report."
    ),
    tags={"triage", "sre"},
)
def triage_incident(
    scenario: Annotated[
        str,
        "Short description of the observed symptoms, e.g. 'payment-api returning 502s, user-db connection pool near capacity'",
    ] = "Production anomaly detected — investigate using available tools",
) -> str:
    """Generate the ReAct-style triage prompt used by the Bedrock inline agent."""
    return f"""You are an autonomous SRE agent triaging a production incident.

OBSERVED SYMPTOMS:
{scenario}

INVESTIGATION PROCESS:
1. Start broad: use search_logs and get_metrics to estimate error rates and hotspots across ALL affected services.
2. Identify which service degraded FIRST using timestamps (check metrics windows + correlate_events).
3. Use correlate_events() on trace_ids seen in anomalies or logs to stitch cross-service failures.
4. Run detect_anomalies to get a systematic view of all rule violations.
5. Form ranked hypotheses with explicit confidence (0.0–1.0) and cite concrete evidence.
6. Confirm or reject the PRIMARY hypothesis using at least TWO distinct tool calls before concluding.

RULES:
- Never state a root cause without citing specific tool outputs (metric snapshots or log lines).
- When you see connection timeouts or pool errors, inspect DB metrics for that window.
- Circuit breaker OPEN implies downstream dependency failure — verify dependency metrics.

OUTPUT FORMAT:
ROOT CAUSE: [one sentence]
CONFIDENCE: [0.0–1.0]
EVIDENCE: [bullet list citing tool outputs]
TIMELINE: [chronological sequence of events]
RESOLUTION STEPS: [actionable remediation steps]
TOOLS_USED: [comma-separated tool names actually invoked]"""


@mcp.prompt(
    name="analyze_service",
    description="Generate a prompt to deeply analyze a single service's health using metrics and logs.",
    tags={"analysis", "sre"},
)
def analyze_service(
    service: Annotated[str, "Service name to analyze, e.g. 'payment-api'"],
    time_window: Annotated[str, "UTC time window as 'HH:MM-HH:MM'"] = "10:00-11:00",
) -> str:
    """Generate a focused service health analysis prompt."""
    return f"""Perform a deep-dive health analysis of the '{service}' service during the window {time_window}.

Steps:
1. Use get_metrics(service="{service}", window="{time_window}") to retrieve all metric snapshots.
2. Use search_logs with queries targeting "{service}" errors and latency spikes.
3. Check for circuit breaker state changes, heap pressure, and connection pool utilization.
4. Identify any trace IDs associated with errors and use correlate_events to check upstream/downstream impact.

Provide:
- A health assessment (HEALTHY / DEGRADED / CRITICAL)
- Key metrics summary (error rate trend, p95 latency, resource utilization)
- Any anomalies detected with severity ratings
- Recommended actions if issues are found"""


# ═══════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    mcp.run()
