"""
Phase 1 — Log + metric simulator for the Log Triage Agent.

Generates realistic correlated JSONL datasets with injectable anomaly scenarios.
Stdlib only (Python 3.11+).

Usage:
  python src/simulator.py --scenario db_exhaustion --output data/
  python src/simulator.py --scenario memory_leak --output data/
  python src/simulator.py --scenario queue_death --output data/
"""

from __future__ import annotations

import argparse
import json
import random
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path


SERVICES = ("auth-service", "payment-api", "user-db", "api-gateway")
# Instances per service for trace correlation
INSTANCES_PER_SERVICE = 3

# Roughly ~20 app log lines/min across 4 services * 60 min ≈ 1200 lines + jitter
BASE_LOGS_PER_SERVICE_PER_MINUTE = {s: 4 for s in SERVICES}
JAVA_STYLE_SERVICES = frozenset({"payment-api", "auth-service"})
QUEUE_OWNER_SERVICE = "payment-api"


class Scenario(str, Enum):
    DB_EXHAUSTION = "db_exhaustion"
    MEMORY_LEAK = "memory_leak"
    QUEUE_DEATH = "queue_death"


@dataclass(frozen=True)
class AppLog:
    timestamp: str
    trace_id: str
    service: str
    level: str
    latency_ms: int
    message: str
    instance_id: str


@dataclass(frozen=True)
class SystemMetricSnapshot:
    """application / JVM + host style metrics"""

    metric_type: str  # always "system"
    timestamp: str
    service: str
    cpu_percent: float
    memory_percent: float
    jvm_heap_used_mb: int
    jvm_heap_max_mb: int
    gc_pause_total_ms: int
    thread_pool_queue_depth: int
    error_rate: float
    latency_p95_ms: int
    circuit_breaker_state: str  # CLOSED / OPEN / HALF_OPEN


@dataclass(frozen=True)
class DBMetricSnapshot:
    metric_type: str  # "db"
    timestamp: str
    service: str
    active_connections: int
    max_connections: int
    waiting_queries: int
    deadlocks_per_min: float


@dataclass(frozen=True)
class QueueMetricSnapshot:
    metric_type: str  # "queue"
    timestamp: str
    service: str
    messages_ready: int
    consumer_count: int
    publish_rate_per_sec: float
    consume_rate_per_sec: float


def _iso(ts: datetime) -> str:
    return ts.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class LogMetricSimulator:
    """Generates correlated app_logs + metrics for 60 minutes; scenario from minute 30."""

    SCENARIO_START_MIN = 30

    def __init__(self, rng: random.Random, start: datetime) -> None:
        self._rng = rng
        self._start = start.replace(second=0, microsecond=0, tzinfo=UTC)

    def generate(
        self,
        duration_mins: int = 60,
        scenario: Scenario | None = None,
    ) -> tuple[list[AppLog], list[SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot]]:
        app_logs: list[AppLog] = []
        metrics: list[SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot] = []

        for minute in range(duration_mins):
            ts_minute = self._start + timedelta(minutes=minute)
            self._emit_minute_baseline(minute, ts_minute, app_logs, metrics)

        if scenario is not None:
            start_idx = self.SCENARIO_START_MIN
            if scenario is Scenario.DB_EXHAUSTION:
                self._inject_db_exhaustion(app_logs, metrics, start_idx, duration_mins)
            elif scenario is Scenario.MEMORY_LEAK:
                self._inject_memory_leak(app_logs, metrics, start_idx, duration_mins)
            elif scenario is Scenario.QUEUE_DEATH:
                self._inject_queue_death(app_logs, metrics, start_idx, duration_mins)

        app_logs.sort(key=lambda x: x.timestamp)
        metrics.sort(key=lambda x: x.timestamp)
        return app_logs, metrics

    def _instance_id(self, service: str, i: int) -> str:
        return f"{service}-{i:02d}-{self._rng.randint(1000, 9999)}"

    def _new_trace(self) -> str:
        return f"tr-{uuid.uuid4().hex[:12]}"

    def _emit_minute_baseline(
        self,
        minute: int,
        ts_minute: datetime,
        app_logs: list[AppLog],
        metrics: list[SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot],
    ) -> None:
        # Per-service system snapshot at end of minute
        for svc in SERVICES:
            cpu = self._rng.uniform(18, 45)
            mem = self._rng.uniform(35, 62)
            if svc in JAVA_STYLE_SERVICES:
                heap_max = 4096
                heap_used = int(self._rng.uniform(800, 1600))
                gc_pause = int(self._rng.uniform(8, 45))
            else:
                heap_max = 512
                heap_used = int(self._rng.uniform(120, 280))
                gc_pause = int(self._rng.uniform(0, 5))
            thr_q = int(self._rng.uniform(0, 15))
            err_r = self._rng.uniform(0.0, 0.02)
            p95 = int(self._rng.uniform(40, 180))
            cb = "CLOSED"

            sm = SystemMetricSnapshot(
                metric_type="system",
                timestamp=_iso(ts_minute + timedelta(seconds=59)),
                service=svc,
                cpu_percent=round(cpu, 1),
                memory_percent=round(mem, 1),
                jvm_heap_used_mb=heap_used,
                jvm_heap_max_mb=heap_max,
                gc_pause_total_ms=gc_pause,
                thread_pool_queue_depth=thr_q,
                error_rate=round(err_r, 4),
                latency_p95_ms=p95,
                circuit_breaker_state=cb,
            )
            metrics.append(sm)

        # DB metrics for user-db (postgres-primary style)
        db_ts = _iso(ts_minute + timedelta(seconds=58))
        metrics.append(
            DBMetricSnapshot(
                metric_type="db",
                timestamp=db_ts,
                service="user-db",
                active_connections=int(self._rng.uniform(40, 95)),
                max_connections=500,
                waiting_queries=int(self._rng.uniform(0, 4)),
                deadlocks_per_min=round(self._rng.uniform(0.0, 0.1), 2),
            )
        )

        # Queue metrics (payment pipeline)
        metrics.append(
            QueueMetricSnapshot(
                metric_type="queue",
                timestamp=_iso(ts_minute + timedelta(seconds=57)),
                service=QUEUE_OWNER_SERVICE,
                messages_ready=int(self._rng.uniform(50, 800)),
                consumer_count=int(self._rng.uniform(4, 12)),
                publish_rate_per_sec=round(self._rng.uniform(80, 220), 1),
                consume_rate_per_sec=round(self._rng.uniform(75, 215), 1),
            )
        )

        # App logs for this minute
        for svc in SERVICES:
            n = BASE_LOGS_PER_SERVICE_PER_MINUTE[svc] + self._rng.randint(-1, 2)
            n = max(1, n)
            for _ in range(n):
                sec = self._rng.randint(0, 59)
                ts = ts_minute + timedelta(seconds=sec, microseconds=self._rng.randint(0, 999_999))
                trace = self._new_trace()
                inst_i = self._rng.randint(0, INSTANCES_PER_SERVICE - 1)
                inst = self._instance_id(svc, inst_i)
                lat = int(self._rng.uniform(15, 120))
                if self._rng.random() < 0.92:
                    level, msg = "INFO", self._baseline_info_message(svc)
                elif self._rng.random() < 0.97:
                    level, msg = "WARN", self._baseline_warn_message(svc)
                else:
                    level, msg = "ERROR", self._baseline_error_message(svc)
                app_logs.append(
                    AppLog(
                        timestamp=_iso(ts),
                        trace_id=trace,
                        service=svc,
                        level=level,
                        latency_ms=lat,
                        message=msg,
                        instance_id=inst,
                    )
                )

    def _baseline_info_message(self, svc: str) -> str:
        pool = [
            "request completed",
            "health check OK",
            "cache hit",
            "token validated",
            "upstream 200",
            "serialized response",
            "routing to handler",
        ]
        return f"{svc}: {self._rng.choice(pool)}"

    def _baseline_warn_message(self, svc: str) -> str:
        return f"{svc}: {self._rng.choice(['slow query', 'retry attempt 1', 'elevated latency', 'degraded deps'])}"

    def _baseline_error_message(self, svc: str) -> str:
        return f"{svc}: {self._rng.choice(['timeout contacting upstream', '5xx from dependency', 'transient disconnect'])}"

    def _inject_db_exhaustion(
        self,
        app_logs: list[AppLog],
        metrics: list[SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot],
        start_min: int,
        duration_mins: int,
    ) -> None:
        """Connections fill over ~15 minutes; waiting_queries rise; downstream timeouts & CB OPEN."""

        def minute_progress(m: int) -> float:
            if m < start_min:
                return 0.0
            return _clamp((m - start_min) / 15.0, 0.0, 1.0)

        # Replace / skew metrics from start_min onward
        for i, rec in enumerate(metrics):
            if rec.metric_type != "db":
                continue
            if rec.service != "user-db":
                continue
            t = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00"))
            minute = int((t - self._start).total_seconds() // 60)
            p = minute_progress(minute)
            if p <= 0:
                continue

            conn = int(80 + (500 - 80) * p**1.35 + self._rng.uniform(-3, 3))
            conn = max(40, min(498, conn))
            wait_q = int(p**1.8 * 180 + self._rng.uniform(0, 8))
            new_rec = DBMetricSnapshot(
                metric_type="db",
                timestamp=rec.timestamp,
                service="user-db",
                active_connections=conn,
                max_connections=500,
                waiting_queries=wait_q,
                deadlocks_per_min=round(p * self._rng.uniform(0.2, 1.2), 2),
            )
            metrics[i] = new_rec

        for i, rec in enumerate(metrics):
            if rec.metric_type != "system":
                continue
            if rec.service not in ("payment-api", "auth-service"):
                continue
            t = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00"))
            minute = int((t - self._start).total_seconds() // 60)
            p = minute_progress(minute)
            if p <= 0:
                continue

            base = rec
            err = base.error_rate + p * self._rng.uniform(0.12, 0.35)
            p95 = int(base.latency_p95_ms + p * self._rng.uniform(800, 3200))
            cb = base.circuit_breaker_state
            if p > 0.55 and rec.service == "payment-api":
                cb = "OPEN"
            elif p > 0.45:
                cb = self._rng.choice(["HALF_OPEN", "OPEN"] if rec.service == "payment-api" else ["HALF_OPEN", "CLOSED"])

            metrics[i] = SystemMetricSnapshot(
                metric_type="system",
                timestamp=base.timestamp,
                service=base.service,
                cpu_percent=min(96.0, base.cpu_percent + p * self._rng.uniform(5, 22)),
                memory_percent=min(94.0, base.memory_percent + p * self._rng.uniform(2, 10)),
                jvm_heap_used_mb=base.jvm_heap_used_mb,
                jvm_heap_max_mb=base.jvm_heap_max_mb,
                gc_pause_total_ms=int(base.gc_pause_total_ms + p * self._rng.uniform(40, 120)),
                thread_pool_queue_depth=int(base.thread_pool_queue_depth + p * self._rng.uniform(40, 120)),
                error_rate=min(0.85, round(err, 4)),
                latency_p95_ms=min(15000, p95),
                circuit_breaker_state=cb,
            )

        # Cascade logs during incident
        for minute in range(start_min, duration_mins):
            p = minute_progress(minute)
            if p <= 0.05:
                continue
            ts_minute = self._start + timedelta(minutes=minute)
            # Shared traces for correlated failures
            trace_db = self._new_trace()

            def add_log(
                svc: str,
                level: str,
                msg: str,
                lat: int,
                trace: str | None = None,
            ) -> None:
                sec = self._rng.randint(0, 59)
                ts = ts_minute + timedelta(seconds=sec)
                inst = self._instance_id(svc, self._rng.randint(0, INSTANCES_PER_SERVICE - 1))
                app_logs.append(
                    AppLog(
                        timestamp=_iso(ts),
                        trace_id=trace or self._new_trace(),
                        service=svc,
                        level=level,
                        latency_ms=lat,
                        message=msg,
                        instance_id=inst,
                    )
                )

            # user-db pressure
            if p > 0.15:
                add_log(
                    "user-db",
                    "WARN",
                    f"user-db: connection wait time elevated pool util {int(80 + 120 * p)}%",
                    int(200 + p * 400),
                    trace_db,
                )
            if p > 0.35:
                add_log(
                    "user-db",
                    "ERROR",
                    "user-db: FATAL remaining connection slots reserved for roles with SUPERUSER",
                    int(400 + p * 800),
                    trace_db,
                )

            # payment-api timeouts then circuit open
            if p > 0.25:
                add_log(
                    "payment-api",
                    "ERROR",
                    "payment-api: HikariPool$PoolTimeout: connection not available after 30000ms",
                    int(3200 + p * 6000),
                    trace_db,
                )
            if p > 0.5:
                add_log(
                    "payment-api",
                    "ERROR",
                    "payment-api: circuit breaker opened for postgres-primary dependency",
                    int(120 + p * 200),
                    trace_db,
                )

            # auth-service dragged by shared DB / identity store
            if p > 0.4:
                add_log(
                    "auth-service",
                    "ERROR",
                    "auth-service: upstream token validation failed: context deadline exceeded",
                    int(2500 + p * 5500),
                    trace_db,
                )

            if p > 0.45 and self._rng.random() < 0.6:
                add_log(
                    "api-gateway",
                    "ERROR",
                    "api-gateway: 502 from payment-api bulkhead rejected",
                    int(90 + p * 150),
                    trace_db,
                )

    def _inject_memory_leak(
        self,
        app_logs: list[AppLog],
        metrics: list[SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot],
        start_min: int,
        duration_mins: int,
    ) -> None:
        """Heap grows slowly; GC pauses spike; latency rises; OOM errors."""

        def leak_progress(m: int) -> float:
            if m < start_min:
                return 0.0
            return _clamp((m - start_min) / 25.0, 0.0, 1.0)

        victim = "payment-api"

        for i, rec in enumerate(metrics):
            if rec.metric_type != "system" or rec.service != victim:
                continue
            t = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00"))
            minute = int((t - self._start).total_seconds() // 60)
            p = leak_progress(minute)
            if p <= 0:
                continue
            base = rec
            heap_used = int(base.jvm_heap_used_mb + (base.jvm_heap_max_mb * 0.92 - base.jvm_heap_used_mb) * p**0.9)
            gc = int(base.gc_pause_total_ms + p**2 * self._rng.uniform(400, 1200))
            p95 = int(base.latency_p95_ms + p**1.5 * self._rng.uniform(400, 2800))
            err = min(0.45, base.error_rate + p * self._rng.uniform(0.05, 0.18))
            metrics[i] = SystemMetricSnapshot(
                metric_type="system",
                timestamp=base.timestamp,
                service=base.service,
                cpu_percent=min(98.0, base.cpu_percent + p * self._rng.uniform(15, 35)),
                memory_percent=min(96.0, base.memory_percent + p * self._rng.uniform(10, 28)),
                jvm_heap_used_mb=min(base.jvm_heap_max_mb - 20, heap_used),
                jvm_heap_max_mb=base.jvm_heap_max_mb,
                gc_pause_total_ms=min(50_000, gc),
                thread_pool_queue_depth=int(base.thread_pool_queue_depth + p * self._rng.uniform(20, 90)),
                error_rate=round(err, 4),
                latency_p95_ms=min(20000, p95),
                circuit_breaker_state="HALF_OPEN" if p > 0.75 and self._rng.random() < 0.3 else base.circuit_breaker_state,
            )

        trace_oom = self._new_trace()
        for minute in range(start_min, duration_mins):
            p = leak_progress(minute)
            if p < 0.2:
                continue
            ts_minute = self._start + timedelta(minutes=minute)

            def add(victim_svc: str, level: str, msg: str, lat: int, tid: str) -> None:
                sec = self._rng.randint(0, 59)
                ts = ts_minute + timedelta(seconds=sec)
                app_logs.append(
                    AppLog(
                        timestamp=_iso(ts),
                        trace_id=tid,
                        service=victim_svc,
                        level=level,
                        latency_ms=lat,
                        message=msg,
                        instance_id=self._instance_id(victim_svc, self._rng.randint(0, 2)),
                    )
                )

            if p > 0.25:
                add(
                    victim,
                    "WARN",
                    f"{victim}: GC overhead > 25% CPU time (heap {int(60 + 35 * p)}% used after full GC)",
                    int(600 + p * 2000),
                    trace_oom,
                )
            if p > 0.5:
                add(
                    victim,
                    "ERROR",
                    f"{victim}: request latency SLA breach p99={int(900 + p * 9000)}ms",
                    int(3000 + p * 9000),
                    trace_oom,
                )
            if p > 0.85:
                add(
                    victim,
                    "ERROR",
                    f"{victim}: java.lang.OutOfMemoryError: Java heap space",
                    int(50 + self._rng.randint(10, 40)),
                    trace_oom,
                )

    def _inject_queue_death(
        self,
        app_logs: list[AppLog],
        metrics: list[SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot],
        start_min: int,
        duration_mins: int,
    ) -> None:
        """Consumers drop to 0; backlog grows; publish rate sustained; correlate in payment-api."""

        def q_prog(m: int) -> float:
            if m < start_min:
                return 0.0
            return _clamp((m - start_min) / 20.0, 0.0, 1.0)

        for i, rec in enumerate(metrics):
            if rec.metric_type != "queue" or rec.service != QUEUE_OWNER_SERVICE:
                continue
            t = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00"))
            minute = int((t - self._start).total_seconds() // 60)
            p = q_prog(minute)
            base = rec
            if p <= 0:
                continue
            ready = int(200 + (50_000 - 200) * p**1.1 + self._rng.uniform(-200, 400))
            consume = float(max(0.0, base.consume_rate_per_sec * (1.0 - p**1.2)))
            if p > 0.35:
                consumers = 0
            elif p > 0.15:
                consumers = max(0, int(base.consumer_count * (1 - p * 3)))
            else:
                consumers = base.consumer_count
            metrics[i] = QueueMetricSnapshot(
                metric_type="queue",
                timestamp=base.timestamp,
                service=QUEUE_OWNER_SERVICE,
                messages_ready=min(900_000, max(0, ready)),
                consumer_count=consumers,
                publish_rate_per_sec=max(base.publish_rate_per_sec * 0.85, round(base.publish_rate_per_sec * (1 - 0.05 * p), 1)),
                consume_rate_per_sec=round(consume, 2),
            )

        trace_q = self._new_trace()
        for minute in range(start_min, duration_mins):
            p = q_prog(minute)
            if p < 0.1:
                continue
            ts_minute = self._start + timedelta(minutes=minute)
            svc = QUEUE_OWNER_SERVICE

            def add(level: str, msg: str, lat: int) -> None:
                sec = self._rng.randint(0, 59)
                ts = ts_minute + timedelta(seconds=sec)
                app_logs.append(
                    AppLog(
                        timestamp=_iso(ts),
                        trace_id=trace_q,
                        service=svc,
                        level=level,
                        latency_ms=lat,
                        message=msg,
                        instance_id=self._instance_id(svc, self._rng.randint(0, 2)),
                    )
                )

            if p > 0.12:
                add("WARN", f"{svc}: consumer heartbeat stale age={int(10 + p * 240)}s", int(120 + p * 400))
            if p > 0.35:
                add(
                    "ERROR",
                    f"{svc}: backlog growth rate {int(p * 4000)} msg/min with zero active consumers",
                    int(200 + p * 600),
                )
            if p > 0.55:
                add("ERROR", f"{svc}: DLQ threshold approaching for order-settlement topic", int(300 + p * 800))

        # gateway sees backlog pressure
        for i, rec in enumerate(metrics):
            if rec.metric_type != "system" or rec.service != "api-gateway":
                continue
            t = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00"))
            minute = int((t - self._start).total_seconds() // 60)
            p = q_prog(minute)
            if p <= 0.2:
                continue
            base = rec
            metrics[i] = SystemMetricSnapshot(
                metric_type="system",
                timestamp=base.timestamp,
                service=base.service,
                cpu_percent=min(92.0, base.cpu_percent + p * 12),
                memory_percent=base.memory_percent,
                jvm_heap_used_mb=base.jvm_heap_used_mb,
                jvm_heap_max_mb=base.jvm_heap_max_mb,
                gc_pause_total_ms=base.gc_pause_total_ms,
                thread_pool_queue_depth=int(base.thread_pool_queue_depth + p * 60),
                error_rate=min(0.35, round(base.error_rate + p * 0.12, 4)),
                latency_p95_ms=int(base.latency_p95_ms + p * self._rng.uniform(200, 1200)),
                circuit_breaker_state=base.circuit_breaker_state,
            )


def _metric_to_jsonable(
    rec: SystemMetricSnapshot | DBMetricSnapshot | QueueMetricSnapshot,
) -> dict:
    d = asdict(rec)
    # Flatten discriminant — already metric_type field
    return d


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate simulated app logs and metrics (Phase 1).")
    p.add_argument(
        "--scenario",
        choices=[s.value for s in Scenario],
        default=None,
        help="Inject anomaly from minute 30 (omit for baseline only).",
    )
    p.add_argument(
        "--output",
        type=str,
        default="data",
        help="Output directory for app_logs.jsonl and metrics.jsonl",
    )
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility.")
    p.add_argument(
        "--start",
        type=str,
        default=None,
        help='ISO UTC start timestamp for minute 0 (default: fixed demo "2025-05-12T10:00:00Z").',
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    rng = random.Random(args.seed)
    start = (
        datetime.fromisoformat(args.start.replace("Z", "+00:00"))
        if args.start
        else datetime(2025, 5, 12, 10, 0, 0, tzinfo=UTC)
    )

    scenario = Scenario(args.scenario) if args.scenario else None
    sim = LogMetricSimulator(rng, start)
    app_logs, metrics = sim.generate(duration_mins=60, scenario=scenario)

    write_jsonl(out_dir / "app_logs.jsonl", [asdict(log) for log in app_logs])
    write_jsonl(out_dir / "metrics.jsonl", [_metric_to_jsonable(m) for m in metrics])

    print(
        json.dumps(
            {
                "output_dir": str(out_dir.resolve()),
                "app_log_lines": len(app_logs),
                "metric_lines": len(metrics),
                "scenario": scenario.value if scenario else None,
                "start_utc": _iso(start),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()