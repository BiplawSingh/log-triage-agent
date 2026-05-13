"""
LangGraph entrypoint for the Log Triage Agent pipeline.

This keeps the existing working modules intact and wraps the full flow as graph
nodes: simulator -> ingest -> detect -> triage -> structure -> save -> optional HTML.

Run from repo root:
  python src/langgraph_pipeline.py --scenario db_exhaustion
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
_DATA = _ROOT / "data"
_REPORTS = _DATA / "reports"


class PipelineState(TypedDict, total=False):
    scenario: str
    quicksight: bool
    metrics_rows: list[dict[str, Any]]
    anomaly_report: Any
    raw_triage: str
    rca: Any
    report_path: str
    html_path: str
    quicksight_ingestion_arn: str


def _ensure_paths() -> None:
    for path in (_SRC, _ROOT):
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


def _configure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


def _worst_severity(anomalies: list[dict[str, Any]]) -> str:
    order = {"P1": 0, "P2": 1, "P3": 2}
    best = "P3"
    for anomaly in anomalies:
        severity = str(anomaly.get("severity", "P3"))
        if order.get(severity, 2) < order.get(best, 2):
            best = severity
    return best


def _load_metrics_rows() -> list[dict[str, Any]]:
    metrics_path = _DATA / "metrics.jsonl"
    rows: list[dict[str, Any]] = []
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def simulate_scenario(state: PipelineState) -> PipelineState:
    print("[graph] simulate_scenario")
    subprocess.run(
        [
            sys.executable,
            str(_SRC / "simulator.py"),
            "--scenario",
            state["scenario"],
            "--output",
            str(_DATA),
        ],
        check=True,
        cwd=str(_ROOT),
    )
    return {}


def ingest_logs(state: PipelineState) -> PipelineState:
    print("[graph] ingest_logs")
    import ingestor

    ingestor.load_data(force_refresh=True)
    return {"metrics_rows": _load_metrics_rows()}


def detect_anomalies(state: PipelineState) -> PipelineState:
    print("[graph] detect_anomalies")
    import detector
    import ingestor

    anomaly_report = detector.detect(ingestor.all_logs, state["metrics_rows"])
    return {"anomaly_report": anomaly_report}


def run_triage_agent(state: PipelineState) -> PipelineState:
    print("[graph] run_triage_agent")
    import agent

    raw_triage = agent.run_triage(state["anomaly_report"])
    return {"raw_triage": raw_triage}


def structure_report(state: PipelineState) -> PipelineState:
    print("[graph] structure_report")
    import report as report_mod

    try:
        rca = report_mod.structure_output(state["raw_triage"])
    except Exception as exc:  # noqa: BLE001 - preserve main.py fallback behavior
        print(f"[warn] structure_output failed ({exc!s}); using heuristic fallback.", file=sys.stderr)
        rca = report_mod.heuristic_report_from_agent_text(
            state["raw_triage"],
            severity=_worst_severity(state["anomaly_report"].anomalies),
        )
    return {"rca": rca}


def save_json_report(state: PipelineState) -> PipelineState:
    print("[graph] save_json_report")
    import report as report_mod

    rca = state["rca"]
    print(report_mod.render_report(rca))

    _REPORTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = _REPORTS / f"incident_{ts}.json"
    out_path.write_text(json.dumps(report_mod.report_to_serializable(rca), indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}", file=sys.stderr)
    return {"report_path": str(out_path)}


def generate_html(state: PipelineState) -> PipelineState:
    print("[graph] generate_html")
    from scripts.report_to_html import render_html

    report_path = Path(state["report_path"])
    with report_path.open(encoding="utf-8") as f:
        payload = json.load(f)

    html_path = report_path.with_suffix(".html")
    html_path.write_text(render_html(payload), encoding="utf-8")
    print(f"HTML report: {html_path}", file=sys.stderr)
    return {"html_path": str(html_path)}


def maybe_publish_quicksight(state: PipelineState) -> PipelineState:
    print("[graph] maybe_publish_quicksight")
    if not state.get("quicksight"):
        return {}

    import report as report_mod

    arn = report_mod.publish_to_quicksight(state["rca"])
    print(f"QuickSight ingestion: {arn}", file=sys.stderr)
    return {"quicksight_ingestion_arn": arn}


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("simulate_scenario", simulate_scenario)
    graph.add_node("ingest_logs", ingest_logs)
    graph.add_node("detect_anomalies", detect_anomalies)
    graph.add_node("run_triage_agent", run_triage_agent)
    graph.add_node("structure_report", structure_report)
    graph.add_node("save_json_report", save_json_report)
    graph.add_node("generate_html", generate_html)
    graph.add_node("maybe_publish_quicksight", maybe_publish_quicksight)

    graph.set_entry_point("simulate_scenario")
    graph.add_edge("simulate_scenario", "ingest_logs")
    graph.add_edge("ingest_logs", "detect_anomalies")
    graph.add_edge("detect_anomalies", "run_triage_agent")
    graph.add_edge("run_triage_agent", "structure_report")
    graph.add_edge("structure_report", "save_json_report")
    graph.add_edge("save_json_report", "generate_html")
    graph.add_edge("generate_html", "maybe_publish_quicksight")
    graph.add_edge("maybe_publish_quicksight", END)
    return graph.compile()


def run_pipeline(*, scenario: str, quicksight: bool = False) -> PipelineState:
    app = build_graph()
    return app.invoke({"scenario": scenario, "quicksight": quicksight})


def main() -> None:
    load_dotenv()
    _ensure_paths()
    _configure_stdout()

    parser = argparse.ArgumentParser(description="Log Triage Agent - LangGraph pipeline")
    parser.add_argument(
        "--scenario",
        required=True,
        choices=["db_exhaustion", "memory_leak", "queue_death"],
        help="Simulator anomaly scenario.",
    )
    parser.add_argument(
        "--quicksight",
        action="store_true",
        help="Publish structured report to QuickSight (requires env vars).",
    )
    args = parser.parse_args()

    final_state = run_pipeline(scenario=args.scenario, quicksight=args.quicksight)
    if final_state.get("report_path"):
        print(f"Final report JSON: {final_state['report_path']}")
    if final_state.get("html_path"):
        print(f"Final report HTML: {final_state['html_path']}")


if __name__ == "__main__":
    main()