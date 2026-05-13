"""
Log ingestion + semantic search: 1-minute windows per service, Titan Embeddings V2, FAISS.

Loads on import: all_logs, index, embeddings (plus internal _chunks for search results).
Persists FAISS state under data/: faiss.index (required), faiss.cache.json, faiss.embeddings.npy.

Dependencies: boto3, faiss-cpu, numpy
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import boto3
import faiss
import numpy as np

# --- Paths --------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"
_APP_LOGS_PATH = _DATA_DIR / "app_logs.jsonl"
_METRICS_PATH = _DATA_DIR / "metrics.jsonl"
_FAISS_INDEX_PATH = _DATA_DIR / "faiss.index"
_FAISS_CACHE_PATH = _DATA_DIR / "faiss.cache.json"
_FAISS_EMB_PATH = _DATA_DIR / "faiss.embeddings.npy"

TITAN_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 1024

# --- Module-level state (populated in _bootstrap) -----------------------------
all_logs: list[dict[str, Any]] = []
index: faiss.IndexFlatL2 | None = None
embeddings: np.ndarray | None = None
_chunks: list[dict[str, Any]] = []  # row i <-> FAISS id i; used by search_similar


def _utc_minute_key(iso_ts: str) -> str:
    dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    return dt.strftime("%H:%M")


def _p95_ms(latencies: list[int]) -> int:
    if not latencies:
        return 0
    s = sorted(latencies)
    idx = int(round(0.95 * (len(s) - 1)))
    return int(s[idx])


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _bedrock_runtime():
    region = os.environ["AWS_REGION"]
    key = os.environ["AWS_ACCESS_KEY_ID"]
    secret = os.environ["AWS_SECRET_ACCESS_KEY"]
    token = os.environ.get("AWS_SESSION_TOKEN")
    kwargs: dict[str, str] = {
        "region_name": region,
        "aws_access_key_id": key,
        "aws_secret_access_key": secret,
    }
    if token:
        kwargs["aws_session_token"] = token
    return boto3.client("bedrock-runtime", **kwargs)


def embed_text(text: str, *, client: Any | None = None) -> np.ndarray:
    """Single-text embedding via Titan Embeddings V2 (1024-d)."""
    client = client or _bedrock_runtime()
    body = json.dumps(
        {
            "inputText": text,
            "dimensions": EMBED_DIM,
            "normalize": True,
        }
    )
    resp = client.invoke_model(
        modelId=TITAN_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json",
    )
    payload = json.loads(resp["body"].read())
    vec = np.array(payload["embedding"], dtype=np.float32)
    if vec.shape[0] != EMBED_DIM:
        raise ValueError(f"Expected embedding dim {EMBED_DIM}, got {vec.shape}")
    return vec.reshape(1, -1)


def embed_texts(texts: list[str]) -> np.ndarray:
    client = _bedrock_runtime()
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        out[i : i + 1, :] = embed_text(t, client=client)
    return out


def _index_metrics_by_window(
    metrics: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    """
    Key (service, minute) -> { 'system': {...} | None, 'db': {...}, 'queue': {...} }.
    Only stores types present for that row.
    """
    out: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for m in metrics:
        svc = str(m["service"])
        minute = _utc_minute_key(str(m["timestamp"]))
        mtype = str(m["metric_type"])
        out[(svc, minute)][mtype] = m
    return dict(out)


def _summarize_chunk(
    service: str,
    minute: str,
    logs: list[dict[str, Any]],
    metric_by_type: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Natural-language chunk + metadata dict for callers / search payloads."""
    errors = [ln for ln in logs if ln.get("level") == "ERROR"]
    warns = [ln for ln in logs if ln.get("level") == "WARN"]
    n = len(logs)
    latencies = [int(ln["latency_ms"]) for ln in logs]
    err_rate = (len(errors) / n) if n else 0.0
    p95_logs = _p95_ms(latencies)

    base = (
        f"{service} at {minute}: {len(errors)} errors ({err_rate * 100:.1f}% error rate), "
        f"p95 latency {p95_logs}ms"
    )
    extra: list[str] = []

    sys_m = metric_by_type.get("system")
    db_m = metric_by_type.get("db")
    q_m = metric_by_type.get("queue")

    if sys_m:
        heap_used = int(sys_m["jvm_heap_used_mb"])
        heap_max = max(int(sys_m["jvm_heap_max_mb"]), 1)
        heap_pct = 100.0 * heap_used / heap_max
        extra.append(f"circuit breaker {sys_m['circuit_breaker_state']}, heap {heap_pct:.0f}% full")
        extra.append(
            f"cpu {float(sys_m['cpu_percent']):.1f}%, metric error_rate {float(sys_m['error_rate']) * 100:.1f}%, "
            f"metric p95 {int(sys_m['latency_p95_ms'])}ms, gc_pause_total_ms {int(sys_m['gc_pause_total_ms'])}ms"
        )
    if db_m:
        ac = int(db_m["active_connections"])
        mx = max(int(db_m["max_connections"]), 1)
        extra.append(
            f"db connections {ac}/{mx} ({100.0 * ac / mx:.1f}% utilization), waiting_queries {int(db_m['waiting_queries'])}, "
            f"deadlocks_per_min {float(db_m['deadlocks_per_min']):.2f}"
        )
    if q_m:
        extra.append(
            f"queue messages_ready {int(q_m['messages_ready'])}, consumer_count {int(q_m['consumer_count'])}, "
            f"publish_rate_per_sec {float(q_m['publish_rate_per_sec']):.1f}, consume_rate_per_sec {float(q_m['consume_rate_per_sec']):.1f}"
        )

    summary = base + ((", " + ", ".join(extra)) if extra else "")
    meta = {
        "service": service,
        "minute": minute,
        "summary": summary,
        "log_count": n,
        "error_count": len(errors),
        "warn_count": len(warns),
        "error_rate": round(err_rate, 5),
        "latency_p95_ms": p95_logs,
    }
    return summary, meta


def _build_windows(
    logs: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return parallel lists: embedding texts, chunk metadata (stable order)."""
    by_svc_min: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ln in logs:
        svc = str(ln["service"])
        minute = _utc_minute_key(str(ln["timestamp"]))
        by_svc_min[(svc, minute)].append(ln)

    met_index = _index_metrics_by_window(metrics)
    keys = sorted(by_svc_min.keys(), key=lambda k: (k[0], k[1]))
    texts: list[str] = []
    metas: list[dict[str, Any]] = []
    for service, minute in keys:
        window_logs = by_svc_min[(service, minute)]
        mtypes = met_index.get((service, minute), {})
        text, meta = _summarize_chunk(service, minute, window_logs, mtypes)
        texts.append(text)
        metas.append(meta)
    return texts, metas


def _fingerprint_inputs() -> str:
    h = hashlib.sha256()
    for p in (_APP_LOGS_PATH, _METRICS_PATH):
        st = p.stat()
        h.update(str(p.resolve()).encode())
        h.update(str(st.st_mtime_ns).encode())
        h.update(str(st.st_size).encode())
    h.update(TITAN_MODEL_ID.encode())
    h.update(str(EMBED_DIM).encode())
    return h.hexdigest()


def _try_load_cache(fingerprint: str) -> bool:
    global index, embeddings, _chunks
    if not _FAISS_INDEX_PATH.is_file() or not _FAISS_CACHE_PATH.is_file():
        return False
    if not _FAISS_EMB_PATH.is_file():
        return False
    try:
        with _FAISS_CACHE_PATH.open(encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("fingerprint") != fingerprint:
            return False
        loaded_chunks = cache.get("chunks")
        if not isinstance(loaded_chunks, list):
            return False
        idx = faiss.read_index(str(_FAISS_INDEX_PATH))
        if not isinstance(idx, faiss.IndexFlatL2):
            return False
        if idx.d != EMBED_DIM or idx.ntotal != len(loaded_chunks):
            return False
        emb = np.load(_FAISS_EMB_PATH)
        if emb.shape != (len(loaded_chunks), EMBED_DIM):
            return False
        index = idx
        embeddings = emb.astype(np.float32, copy=False)
        _chunks = loaded_chunks
        return True
    except (OSError, json.JSONDecodeError, ValueError):
        return False


def _save_cache(
    fingerprint: str,
    chunks: list[dict[str, Any]],
    emb: np.ndarray,
    idx: faiss.IndexFlatL2,
) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": fingerprint, "model": TITAN_MODEL_ID, "dim": EMBED_DIM, "chunks": chunks}
    with _FAISS_CACHE_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    faiss.write_index(idx, str(_FAISS_INDEX_PATH))
    np.save(_FAISS_EMB_PATH, emb.astype(np.float32, copy=False))


def _build_index_from_scratch(texts: list[str]) -> tuple[faiss.IndexFlatL2, np.ndarray]:
    if not texts:
        return faiss.IndexFlatL2(EMBED_DIM), np.zeros((0, EMBED_DIM), dtype=np.float32)
    emb = embed_texts(texts)
    idx = faiss.IndexFlatL2(EMBED_DIM)
    idx.add(emb)
    return idx, emb


def _bootstrap() -> None:
    global all_logs, index, embeddings, _chunks

    all_logs[:] = _load_jsonl(_APP_LOGS_PATH)
    metrics = _load_jsonl(_METRICS_PATH)

    fp = _fingerprint_inputs()
    if _try_load_cache(fp):
        return

    texts, metas = _build_windows(all_logs, metrics)
    idx, emb = _build_index_from_scratch(texts)
    merged_meta: list[dict[str, Any]] = []
    for m, t in zip(metas, texts, strict=True):
        mm = dict(m)
        mm["embedding_text"] = t
        merged_meta.append(mm)
    index = idx
    embeddings = emb
    _chunks = merged_meta
    _save_cache(fp, merged_meta, emb, idx)


_bootstrap()


def get_window(service: str, minute: str) -> list[dict[str, Any]]:
    """Raw app log dicts for the given UTC minute bucket (HH:MM) and service."""
    out: list[dict[str, Any]] = []
    for ln in all_logs:
        if str(ln.get("service")) != service:
            continue
        if _utc_minute_key(str(ln["timestamp"])) != minute:
            continue
        out.append(ln)
    out.sort(key=lambda x: x.get("timestamp", ""))
    return out


def search_similar(query: str, k: int = 8) -> list[dict[str, Any]]:
    """
    Embed query via Titan V2 and return top-k chunks with L2 distance (lower is better).
    Each item includes chunk metadata plus 'distance' and 'embedding_text'.
    """
    idx = index
    if idx is None or idx.ntotal == 0:
        return []
    k = max(1, min(k, int(idx.ntotal)))
    q = embed_text(query)
    distances, ids = idx.search(q, k)
    results: list[dict[str, Any]] = []
    for dist, rid in zip(distances[0].tolist(), ids[0].tolist(), strict=True):
        if rid < 0:
            continue
        base = dict(_chunks[int(rid)])
        base["distance"] = float(dist)
        base["rank"] = len(results)
        results.append(base)
    return results


def load_data(force_refresh: bool = False) -> None:
    """Reload JSONL files and optionally rebuild embeddings (invalidate cache when True)."""
    global all_logs, index, embeddings, _chunks
    if force_refresh:
        for p in (_FAISS_INDEX_PATH, _FAISS_CACHE_PATH, _FAISS_EMB_PATH):
            try:
                p.unlink()
            except OSError:
                pass
    _bootstrap()