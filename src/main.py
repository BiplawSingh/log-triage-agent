"""
CLI entrypoint: simulator → ingestor → detector → agent → structured report (Phase 5).

Run from repo root:
  python src/main.py --scenario db_exhaustion
  python src/main.py --scenario memory_leak --quicksight
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
_DATA = _ROOT / "data"
_REPORTS = _DATA / "reports"


def _ensure_src_path() -> None:
    s = str(_SRC)
    if s not in sys.path:
        sys.path.insert(0, s)


def _worst_severity(anomalies: list[dict]) -> str:
    order = {"P1": 0, "P2": 1, "P3": 2}
    best = "P3"
    for a in anomalies:
        s = str(a.get("severity", "P3"))
        if order.get(s, 2) < order.get(best, 2):
            best = s
    return best


def main() -> None:
    load_dotenv()
    _ensure_src_path()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    parser = argparse.ArgumentParser(description="Log Triage Agent — full pipeline")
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

    subprocess.run(
        [
            sys.executable,
            str(_SRC / "simulator.py"),
            "--scenario",
            args.scenario,
            "--output",
            str(_DATA),
        ],
        check=True,
        cwd=str(_ROOT),
    )

    import agent
    import detector
    import ingestor
    import report as report_mod

    ingestor.load_data(force_refresh=True)

    metrics_rows: list[dict] = []
    mp = _DATA / "metrics.jsonl"
    if mp.is_file():
        with mp.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metrics_rows.append(json.loads(line))

    anomaly_report = detector.detect(ingestor.all_logs, metrics_rows)

    raw_triage = agent.run_triage(anomaly_report)

    try:
        rca = report_mod.structure_output(raw_triage)
    except Exception as exc:  # noqa: BLE001 — fallback for offline / parse errors
        print(f"[warn] structure_output failed ({exc!s}); using heuristic fallback.", file=sys.stderr)
        rca = report_mod.heuristic_report_from_agent_text(
            raw_triage, severity=_worst_severity(anomaly_report.anomalies)
        )

    print(report_mod.render_report(rca))

    _REPORTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = _REPORTS / f"incident_{ts}.json"
    out_path.write_text(json.dumps(report_mod.report_to_serializable(rca), indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}", file=sys.stderr)

    if args.quicksight:
        arn = report_mod.publish_to_quicksight(rca)
        print(f"QuickSight ingestion: {arn}", file=sys.stderr)


if __name__ == "__main__":
    main()