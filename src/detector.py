"""
Rule-based anomaly detector — runs before the LLM agent.

Input is plain dict lists (same shapes as ingestor / JSONL): application logs and metric rows.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any


DEFAULT_THRESHOLDS: dict[str, float | int] = {
    "error_rate": 0.15,
    "latency_p95_ms": 500,
    "heap_percent": 0.90,
    "db_conn_percent": 0.90,
    "queue_backlog_messages": 10_000,
}


def _utc_minute_key(iso_ts: str) -> str:
    dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    return dt.strftime("%H:%M")


def _reference_date(logs: list[dict[str, Any]], metrics: list[dict[str, Any]]) -> date:
    for ln in logs:
        ts = ln.get("timestamp")
        if ts:
            return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).date()
    for m in metrics:
        ts = m.get("timestamp")
        if ts:
            return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).date()
    return datetime.now(tz=timezone.utc).date()


def _minute_window_start_iso(day: date, minute_hhmm: str) -> str:
    hh, mm = minute_hhmm.split(":")
    dt = datetime(day.year, day.month, day.day, int(hh), int(mm), 0, tzinfo=timezone.utc)
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def _p95(latencies: list[int]) -> int:
    if not latencies:
        return 0
    s = sorted(latencies)
    idx = int(round(0.95 * (len(s) - 1)))
    return int(s[idx])


def _severity(error_rate: float, circuit_open: bool, heap_pct: float | None) -> str:
    """
    P1 = error_rate > 50% OR circuit breaker OPEN
    P2 = error_rate > 15% OR heap > 90%
    P3 = everything else
    """
    if circuit_open or error_rate > 0.50:
        return "P1"
    if error_rate > 0.15 or (heap_pct is not None and heap_pct > 90.0):
        return "P2"
    return "P3"


def _severity_rank(s: str) -> int:
    return {"P1": 0, "P2": 1, "P3": 2}.get(s, 3)


def _sample_errors(window_logs: list[dict[str, Any]], limit: int = 3) -> list[str]:
    msgs: list[str] = []
    seen: set[str] = set()
    for ln in window_logs:
        if str(ln.get("level")) != "ERROR":
            continue
        msg = str(ln.get("message", "")).strip()
        if not msg or msg in seen:
            continue
        seen.add(msg)
        msgs.append(msg)
        if len(msgs) >= limit:
            break
    return msgs


def _merge_thresholds(overrides: dict[str, Any] | None) -> dict[str, float | int]:
    base: dict[str, float | int] = dict(DEFAULT_THRESHOLDS)
    if overrides:
        base.update({k: overrides[k] for k in overrides})
    return base


@dataclass(frozen=True)
class AnomalyReport:
    anomalies: list[dict[str, Any]]
    summary: str
    earliest_anomaly_time: str | None
    affected_services: list[str]


def detect(
    logs: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    thresholds: dict[str, Any] | None = None,
) -> AnomalyReport:
    """
    Scan logs + metrics for rule violations per UTC minute window.

    Each anomaly dict includes:
      type, service, minute (HH:MM), severity (P1|P2|P3),
      metrics_snapshot, sample_error_messages (up to 3 from logs in that window).
    """
    thr = _merge_thresholds(thresholds)
    err_thr = float(thr["error_rate"])
    lat_thr = float(thr["latency_p95_ms"])
    heap_thr = float(thr["heap_percent"])
    db_thr = float(thr["db_conn_percent"])
    q_thr = int(thr["queue_backlog_messages"])

    ref_day = _reference_date(logs, metrics)

    log_windows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ln in logs:
        svc = str(ln["service"])
        minute = _utc_minute_key(str(ln["timestamp"]))
        log_windows[(svc, minute)].append(ln)

    anomalies: list[dict[str, Any]] = []

    for (svc, minute), window_logs in log_windows.items():
        lats = [int(x["latency_ms"]) for x in window_logs]
        n = len(window_logs)
        errors_n = sum(1 for x in window_logs if str(x.get("level")) == "ERROR")
        error_rate = errors_n / n if n else 0.0
        p95 = _p95(lats)
        window_iso = _minute_window_start_iso(ref_day, minute)
        samples = _sample_errors(window_logs)

        if error_rate > err_thr:
            sev = _severity(error_rate, circuit_open=False, heap_pct=None)
            anomalies.append(
                {
                    "type": "ERROR_SPIKE",
                    "service": svc,
                    "minute": minute,
                    "severity": sev,
                    "metrics_snapshot": {
                        "window_start": window_iso,
                        "window_log_count": n,
                        "error_count": errors_n,
                        "error_rate": round(error_rate, 5),
                        "p95_latency_ms": p95,
                    },
                    "sample_error_messages": samples,
                }
            )

        if n > 0 and p95 > lat_thr:
            sev = _severity(error_rate, circuit_open=False, heap_pct=None)
            anomalies.append(
                {
                    "type": "HIGH_LATENCY",
                    "service": svc,
                    "minute": minute,
                    "severity": sev,
                    "metrics_snapshot": {
                        "window_start": window_iso,
                        "window_log_count": n,
                        "error_rate": round(error_rate, 5),
                        "p95_latency_ms": p95,
                    },
                    "sample_error_messages": samples,
                }
            )

    met_by_svc_min: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for m in metrics:
        svc = str(m["service"])
        minute = _utc_minute_key(str(m["timestamp"]))
        mtype = str(m["metric_type"])
        met_by_svc_min[(svc, minute)][mtype] = m

    for (svc, minute), bundle in met_by_svc_min.items():
        window_iso = _minute_window_start_iso(ref_day, minute)
        window_logs = log_windows.get((svc, minute), [])
        samples = _sample_errors(window_logs)
        errors_n = sum(1 for x in window_logs if str(x.get("level")) == "ERROR")
        n = len(window_logs)
        log_er = errors_n / n if n else 0.0

        sys_m = bundle.get("system")
        if sys_m:
            heap_used = float(sys_m["jvm_heap_used_mb"])
            heap_max = max(float(sys_m["jvm_heap_max_mb"]), 1.0)
            heap_pct = 100.0 * heap_used / heap_max
            cb = str(sys_m.get("circuit_breaker_state", "CLOSED"))
            metric_er = float(sys_m.get("error_rate", 0.0))

            if heap_used / heap_max > heap_thr:
                sev = _severity(max(log_er, metric_er), circuit_open=False, heap_pct=heap_pct)
                anomalies.append(
                    {
                        "type": "HEAP_PRESSURE",
                        "service": svc,
                        "minute": minute,
                        "severity": sev,
                        "metrics_snapshot": {
                            "window_start": window_iso,
                            "timestamp": sys_m["timestamp"],
                            "jvm_heap_used_mb": int(heap_used),
                            "jvm_heap_max_mb": int(heap_max),
                            "heap_percent": round(heap_pct, 2),
                            "metric_error_rate": metric_er,
                            "circuit_breaker_state": cb,
                        },
                        "sample_error_messages": samples,
                    }
                )

            if cb == "OPEN":
                sev = _severity(max(log_er, metric_er), circuit_open=True, heap_pct=None)
                anomalies.append(
                    {
                        "type": "CIRCUIT_OPEN",
                        "service": svc,
                        "minute": minute,
                        "severity": sev,
                        "metrics_snapshot": {
                            "window_start": window_iso,
                            "timestamp": sys_m["timestamp"],
                            "circuit_breaker_state": cb,
                            "metric_error_rate": round(metric_er, 5),
                            "latency_p95_ms": int(sys_m["latency_p95_ms"]),
                            "cpu_percent": round(float(sys_m["cpu_percent"]), 2),
                        },
                        "sample_error_messages": samples,
                    }
                )

        db_m = bundle.get("db")
        if db_m:
            ac = float(db_m["active_connections"])
            mx = max(float(db_m["max_connections"]), 1.0)
            util = ac / mx
            if util > db_thr:
                sev = _severity(log_er, circuit_open=False, heap_pct=None)
                anomalies.append(
                    {
                        "type": "DB_EXHAUSTION",
                        "service": svc,
                        "minute": minute,
                        "severity": sev,
                        "metrics_snapshot": {
                            "window_start": window_iso,
                            "timestamp": db_m["timestamp"],
                            "active_connections": int(ac),
                            "max_connections": int(mx),
                            "connection_utilization": round(util, 4),
                            "waiting_queries": int(db_m["waiting_queries"]),
                            "deadlocks_per_min": float(db_m["deadlocks_per_min"]),
                        },
                        "sample_error_messages": samples,
                    }
                )

        q_m = bundle.get("queue")
        if q_m:
            ready = int(q_m["messages_ready"])
            consumers = int(q_m["consumer_count"])
            if ready > q_thr and consumers == 0:
                sev = _severity(log_er, circuit_open=False, heap_pct=None)
                anomalies.append(
                    {
                        "type": "QUEUE_BACKLOG",
                        "service": svc,
                        "minute": minute,
                        "severity": sev,
                        "metrics_snapshot": {
                            "window_start": window_iso,
                            "timestamp": q_m["timestamp"],
                            "messages_ready": ready,
                            "consumer_count": consumers,
                            "publish_rate_per_sec": float(q_m["publish_rate_per_sec"]),
                            "consume_rate_per_sec": float(q_m["consume_rate_per_sec"]),
                        },
                        "sample_error_messages": samples,
                    }
                )

    def anomaly_key(a: dict[str, Any]) -> tuple[str, str, str]:
        return (str(a["type"]), str(a["service"]), str(a["minute"]))

    seen_keys: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for a in anomalies:
        k = anomaly_key(a)
        if k in seen_keys:
            continue
        seen_keys.add(k)
        deduped.append(a)

    def sort_ts(entry: dict[str, Any]) -> str:
        snap = entry.get("metrics_snapshot") or {}
        return str(snap.get("timestamp") or snap.get("window_start") or "")

    deduped.sort(key=lambda a: (_severity_rank(str(a["severity"])), sort_ts(a)))

    svcs = sorted({str(a["service"]) for a in deduped})
    p1 = sum(1 for a in deduped if a["severity"] == "P1")
    p2 = sum(1 for a in deduped if a["severity"] == "P2")
    p3 = sum(1 for a in deduped if a["severity"] == "P3")

    n_found = len(deduped)
    n_svc = len(svcs)
    summary = f"Detected {n_found} anomalies across {n_svc} services ({p1} P1, {p2} P2, {p3} P3)"

    earliest: str | None = None
    parsed_times: list[datetime] = []
    for a in deduped:
        snap = a.get("metrics_snapshot") or {}
        ts_raw = snap.get("timestamp") or snap.get("window_start")
        if not ts_raw:
            continue
        try:
            parsed_times.append(datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")))
        except ValueError:
            continue
    if parsed_times:
        earliest_dt = min(parsed_times)
        earliest = earliest_dt.isoformat(timespec="seconds").replace("+00:00", "Z")

    return AnomalyReport(
        anomalies=deduped,
        summary=summary,
        earliest_anomaly_time=earliest,
        affected_services=svcs,
    )