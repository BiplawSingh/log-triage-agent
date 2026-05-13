"""
ReAct-style incident triage agent on Amazon Bedrock.

Uses boto3 ``bedrock-agent-runtime`` ``invoke_inline_agent`` with RETURN_CONTROL action groups
so tools execute locally as Python functions.

Note: PyPI publishes ``bedrock-agentcore`` (runtime/deployment helpers); there is no
``amazon-bedrock-agentcore`` package. This module keeps a minimal ``agentcore.tool``
decorator compatible with the hackathon brief.
"""

from __future__ import annotations

import inspect
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from bedrock_models import INLINE_AGENT_MODEL_ID
from detector import AnomalyReport


ACTION_GROUP_NAME = "LogTriageTools"

_TOOLS: dict[str, Callable[..., str]] = {}


class agentcore:
    """Tiny shim so call sites can use ``@agentcore.tool``."""

    @staticmethod
    def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
        _TOOLS[fn.__name__] = fn  # type: ignore[assignment]
        return fn


SYSTEM_PROMPT = """You are an autonomous SRE agent triaging production incidents.

<process>
1. Start broad: use tools to estimate error rates and hotspots across ALL affected services (search_logs + get_metrics).
2. Identify which service degraded FIRST using timestamps (metrics windows + correlate_events).
3. Use correlate_events() on trace_ids seen in anomalies or logs to stitch cross-service failures.
4. Form ranked hypotheses with explicit confidence (0.0–1.0) and cite concrete evidence (metric fields, log messages).
5. Confirm or reject the PRIMARY hypothesis using at least TWO distinct tool calls before concluding.
</process>

<rules>
- Never state a root cause without citing specific tool outputs (metric snapshots or log lines).
- When you see connection timeouts or pool errors on app logs, inspect DB metrics for that window with get_metrics().
- Circuit breaker OPEN implies downstream dependency failure—verify dependency metrics before blaming the caller alone.
</rules>

<output_format>
Continue reasoning step-by-step until evidence supports a conclusion. End your final reply with:

ROOT CAUSE: [one sentence]
CONFIDENCE: [0.0–1.0]
EVIDENCE: [bullet list citing tool outputs]
TOOLS_USED: [comma-separated tool names actually invoked]
</output_format>
"""


def _bedrock_agent_runtime_client():
    region = os.environ["AWS_REGION"]
    kwargs: dict[str, str] = {
        "region_name": region,
        "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
    }
    tok = os.environ.get("AWS_SESSION_TOKEN")
    if tok:
        kwargs["aws_session_token"] = tok
    return boto3.client(
        "bedrock-agent-runtime",
        config=Config(read_timeout=600, connect_timeout=10),
        **kwargs,
    )


def _minute_from_ts(iso_ts: str) -> str:
    dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    return dt.strftime("%H:%M")


_to_minutes_cache: dict[str, int] = {}


def _hhmm_to_minutes(hhmm: str) -> int:
    if hhmm not in _to_minutes_cache:
        h, m = hhmm.strip().split(":", maxsplit=1)
        _to_minutes_cache[hhmm] = int(h) * 60 + int(m)
    return _to_minutes_cache[hhmm]


def _minute_in_closed_interval(cur: str, start: str, end: str) -> bool:
    c = _hhmm_to_minutes(cur)
    return _hhmm_to_minutes(start) <= c <= _hhmm_to_minutes(end)


_metrics_rows: list[dict[str, Any]] | None = None


def _load_metrics_rows() -> list[dict[str, Any]]:
    global _metrics_rows
    if _metrics_rows is None:
        path = Path(__file__).resolve().parent.parent / "data" / "metrics.jsonl"
        rows: list[dict[str, Any]] = []
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        _metrics_rows = rows
    return _metrics_rows


@agentcore.tool
def search_logs(query: str) -> str:
    """Semantic search over 1-minute aggregated log chunks (ingestor + FAISS)."""
    import ingestor as _ing

    hits = _ing.search_similar(query, k=8)
    return json.dumps(hits, ensure_ascii=False)


@agentcore.tool
def get_metrics(service: str, window: str) -> str:
    """Return metric snapshots for ``service`` between UTC minute bounds ``HH:MM-HH:MM`` inclusive."""
    span = window.replace(" ", "")
    parts = span.split("-", maxsplit=1)
    if len(parts) != 2:
        return json.dumps({"error": 'window must look like "10:20-10:25" (UTC HH:MM-HH:MM)'})
    start_m, end_m = parts[0].strip(), parts[1].strip()
    rows = _load_metrics_rows()
    out = []
    for row in rows:
        if str(row.get("service")) != service:
            continue
        minute = _minute_from_ts(str(row["timestamp"]))
        if _minute_in_closed_interval(minute, start_m, end_m):
            out.append(row)
    return json.dumps(out, ensure_ascii=False)


@agentcore.tool
def correlate_events(trace_id: str) -> str:
    """Fetch all application log lines sharing ``trace_id``, sorted by timestamp."""
    import ingestor as _ing

    hits = [dict(ln) for ln in _ing.all_logs if str(ln.get("trace_id")) == trace_id]
    hits.sort(key=lambda x: str(x.get("timestamp", "")))
    return json.dumps(hits, ensure_ascii=False)


def _function_definitions_for_action_group() -> list[dict[str, Any]]:
    defs: list[dict[str, Any]] = []
    for fn_name, fn in _TOOLS.items():
        sig = inspect.signature(fn)
        params_map: dict[str, Any] = {}
        for pname in sig.parameters:
            params_map[pname] = {
                "description": f"{pname} argument for {fn_name}.",
                "required": True,
                "type": "string",
            }
        defs.append(
            {
                "name": fn_name,
                "description": (inspect.cleandoc(fn.__doc__ or "").strip() or fn_name),
                "parameters": params_map,
            }
        )
    return defs


def _build_action_group() -> dict[str, Any]:
    return {
        "actionGroupName": ACTION_GROUP_NAME,
        "description": "Local observability tools backed by ingestor outputs.",
        "actionGroupExecutor": {"customControl": "RETURN_CONTROL"},
        "functionSchema": {"functions": _function_definitions_for_action_group()},
    }


def _invoke_tools_from_return_control(rc: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for inp in rc.get("invocationInputs") or []:
        fi = inp.get("functionInvocationInput")
        if not fi:
            continue
        ag_name = fi["actionGroup"]
        fn_name = fi["function"]
        kwargs = {}
        for p in fi.get("parameters") or []:
            kwargs[p["name"]] = p.get("value")
        tool_fn = _TOOLS.get(fn_name)
        if tool_fn is None:
            body = json.dumps({"error": f"unknown tool {fn_name!r}"})
        else:
            try:
                body = tool_fn(**kwargs)
            except Exception as exc:  # noqa: BLE001 — surface tool failures to the model
                body = json.dumps({"error": repr(exc)})
        results.append(
            {
                "functionResult": {
                    "actionGroup": ag_name,
                    "function": fn_name,
                    "responseBody": {"TEXT": {"body": body}},
                }
            }
        )
    return results


def _stream_inline_agent(
    completion_stream: Any,
    *,
    verbose: bool,
) -> tuple[str, dict[str, Any] | None, list[str]]:
    text_chunks: list[str] = []
    traces: list[str] = []
    return_control: dict[str, Any] | None = None
    for event in completion_stream:
        if verbose:
            if "trace" in event:
                traces.append(json.dumps(event["trace"], default=str)[:16000])
            elif "returnControl" in event:
                traces.append(json.dumps(event["returnControl"], default=str)[:16000])
        if "chunk" in event:
            raw = event["chunk"].get("bytes") or b""
            if isinstance(raw, bytes):
                text_chunks.append(raw.decode("utf-8", errors="replace"))
        if "returnControl" in event:
            return_control = event["returnControl"]
    return "".join(text_chunks), return_control, traces


@dataclass
class AgentCoreExecutor:
    """Inline-agent executor matching brief knobs (max_iterations, verbose)."""

    max_iterations: int = 10
    verbose: bool = True

    def run(self, user_prompt: str) -> str:
        client = _bedrock_agent_runtime_client()
        session_id = ("lt-" + uuid.uuid4().hex)[:99]
        action_group = _build_action_group()

        sections: list[str] = []
        pending_results: list[dict[str, Any]] | None = None
        invocation_id: str | None = None

        for iteration in range(self.max_iterations):
            req: dict[str, Any] = {
                "sessionId": session_id,
                "foundationModel": INLINE_AGENT_MODEL_ID,
                "instruction": SYSTEM_PROMPT,
                "enableTrace": self.verbose,
                "actionGroups": [action_group],
                "endSession": False,
            }
            if pending_results is None:
                req["inputText"] = user_prompt
            else:
                req["inlineSessionState"] = {
                    "invocationId": invocation_id,
                    "returnControlInvocationResults": pending_results,
                }

            resp = client.invoke_inline_agent(**req)
            completion = resp["completion"]

            answer_text, rc, trace_lines = _stream_inline_agent(completion, verbose=self.verbose)

            header = f"=== InlineAgent iteration {iteration + 1} ==="
            block_parts = [header]
            if self.verbose and trace_lines:
                block_parts.append("[trace]")
                block_parts.extend(trace_lines)
            if answer_text.strip():
                block_parts.append("[assistant_chunk]")
                block_parts.append(answer_text.strip())
            sections.append("\n".join(block_parts))

            if not rc:
                break

            invocation_id = rc.get("invocationId")
            pending_results = _invoke_tools_from_return_control(rc)
            if not pending_results:
                sections.append("[agent] returnControl contained no functionInvocationInput — stopping.")
                break
        else:
            sections.append(f"[agent] Stopped after {self.max_iterations} iterations (limit).")

        return "\n\n".join(sections)


def run_triage(anomaly_report: AnomalyReport) -> str:
    """
    Feed detector output into the inline Bedrock agent and return raw reasoning + conclusion text.
    """
    payload = {
        "summary": anomaly_report.summary,
        "earliest_anomaly_time": anomaly_report.earliest_anomaly_time,
        "affected_services": anomaly_report.affected_services,
        "anomalies": anomaly_report.anomalies,
    }
    user_prompt = (
        "Anomaly detector output (JSON):\n"
        + json.dumps(payload, indent=2)
        + "\nInvestigate using tools. Follow <process> and document calls."
    )
    executor = AgentCoreExecutor(max_iterations=10, verbose=True)
    return executor.run(user_prompt)