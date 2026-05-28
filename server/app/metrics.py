from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

try:
    from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram, generate_latest
    from prometheus_client.platform_collector import PlatformCollector
    from prometheus_client.process_collector import ProcessCollector

    _PROM_AVAILABLE = True
except Exception:  # pragma: no cover
    _PROM_AVAILABLE = False
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
    REGISTRY = None

    class _NoopMetric:  # pragma: no cover
        def labels(self, *_: Any, **__: Any) -> "_NoopMetric":
            return self

        def inc(self, *_: Any, **__: Any) -> None:
            return None

        def observe(self, *_: Any, **__: Any) -> None:
            return None

        def set(self, *_: Any, **__: Any) -> None:
            return None

    def Counter(*_: Any, **__: Any) -> _NoopMetric:  # type: ignore[misc]
        return _NoopMetric()

    def Gauge(*_: Any, **__: Any) -> _NoopMetric:  # type: ignore[misc]
        return _NoopMetric()

    def Histogram(*_: Any, **__: Any) -> _NoopMetric:  # type: ignore[misc]
        return _NoopMetric()

    def generate_latest(*_: Any, **__: Any) -> bytes:  # type: ignore[misc]
        return b"# prometheus_client not installed; metrics disabled\n"


try:
    import psutil  # type: ignore

    _PSUTIL_AVAILABLE = True
except Exception:  # pragma: no cover
    psutil = None
    _PSUTIL_AVAILABLE = False


APP_METRICS_PREFIX = "avatar"
_START_TIME = time.time()


def _buckets_seconds() -> tuple[float, ...]:
    # Tuned for local inference: fast stages (<100ms) and slow stages (seconds).
    return (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 7.5, 12.5, 20.0, 30.0, 60.0)


# -------- HTTP (request-level) --------

HTTP_REQUESTS_TOTAL = Counter(
    f"{APP_METRICS_PREFIX}_http_requests_total",
    "HTTP requests count",
    labelnames=("method", "path", "status"),
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    f"{APP_METRICS_PREFIX}_http_request_duration_seconds",
    "HTTP request duration in seconds",
    labelnames=("method", "path"),
    buckets=_buckets_seconds(),
)
HTTP_EXCEPTIONS_TOTAL = Counter(
    f"{APP_METRICS_PREFIX}_http_exceptions_total",
    "Unhandled exceptions while serving HTTP",
    labelnames=("method", "path", "exc_type"),
)


# -------- Pipeline / stage metrics --------

STAGE_DURATION_SECONDS = Histogram(
    f"{APP_METRICS_PREFIX}_stage_duration_seconds",
    "Duration of pipeline stages in seconds",
    labelnames=("stage",),
    buckets=_buckets_seconds(),
)
STAGE_ERRORS_TOTAL = Counter(
    f"{APP_METRICS_PREFIX}_stage_errors_total",
    "Stage errors count",
    labelnames=("stage", "err"),
)

OLLAMA_REQUEST_DURATION_SECONDS = Histogram(
    f"{APP_METRICS_PREFIX}_ollama_request_duration_seconds",
    "Ollama HTTP request duration in seconds",
    labelnames=("op", "model"),
    buckets=_buckets_seconds(),
)
OLLAMA_ERRORS_TOTAL = Counter(
    f"{APP_METRICS_PREFIX}_ollama_errors_total",
    "Ollama request errors",
    labelnames=("op", "err"),
)

TEXT_CHARS = Histogram(
    f"{APP_METRICS_PREFIX}_text_chars",
    "Text sizes (characters)",
    labelnames=("kind",),
    buckets=(1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384),
)
BYTES = Histogram(
    f"{APP_METRICS_PREFIX}_bytes",
    "Payload sizes (bytes)",
    labelnames=("kind",),
    buckets=(128, 512, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864),
)
COUNT = Histogram(
    f"{APP_METRICS_PREFIX}_count",
    "Generic small integer counts",
    labelnames=("kind",),
    buckets=(0, 1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128),
)

RAG_BUILD_DURATION_SECONDS = Histogram(
    f"{APP_METRICS_PREFIX}_rag_build_duration_seconds",
    "RAG index build duration in seconds",
    buckets=_buckets_seconds(),
)
RAG_INDEX_LOAD_DURATION_SECONDS = Histogram(
    f"{APP_METRICS_PREFIX}_rag_index_load_duration_seconds",
    "RAG index load duration in seconds",
    buckets=_buckets_seconds(),
)
RAG_INDEX_CHUNKS = Gauge(
    f"{APP_METRICS_PREFIX}_rag_index_chunks",
    "Number of chunks currently loaded in the RAG index",
)


# -------- Resource / process gauges --------

PROCESS_UPTIME_SECONDS = Gauge(
    f"{APP_METRICS_PREFIX}_process_uptime_seconds",
    "Process uptime in seconds",
)
PROCESS_RSS_BYTES = Gauge(
    f"{APP_METRICS_PREFIX}_process_rss_bytes",
    "Process resident memory (RSS) in bytes",
)
PROCESS_VMS_BYTES = Gauge(
    f"{APP_METRICS_PREFIX}_process_vms_bytes",
    "Process virtual memory (VMS) in bytes",
)
PROCESS_CPU_PERCENT = Gauge(
    f"{APP_METRICS_PREFIX}_process_cpu_percent",
    "Process CPU percent (psutil-based)",
)
PROCESS_THREADS = Gauge(
    f"{APP_METRICS_PREFIX}_process_threads",
    "Process threads count",
)
PROCESS_OPEN_FDS = Gauge(
    f"{APP_METRICS_PREFIX}_process_open_fds",
    "Process open file descriptors (best-effort)",
)


def update_process_gauges() -> None:
    PROCESS_UPTIME_SECONDS.set(max(0.0, time.time() - _START_TIME))
    if not _PSUTIL_AVAILABLE:
        return

    try:
        p = psutil.Process(os.getpid())
        mi = p.memory_info()
        PROCESS_RSS_BYTES.set(int(getattr(mi, "rss", 0)))
        PROCESS_VMS_BYTES.set(int(getattr(mi, "vms", 0)))
        PROCESS_THREADS.set(int(p.num_threads()))
        # interval=None: uses last computed value; caller should scrape repeatedly.
        PROCESS_CPU_PERCENT.set(float(p.cpu_percent(interval=None)))
        try:
            PROCESS_OPEN_FDS.set(int(p.num_fds()))  # not on Windows
        except Exception:
            PROCESS_OPEN_FDS.set(0)
    except Exception:
        # Never break the app because of metrics collection.
        return


@contextmanager
def stage_timer(stage: str, *, on_error: str | None = None) -> Iterator[Callable[[], float]]:
    """
    Context manager that measures stage duration.

    Usage:
      with stage_timer("stt_transcribe") as elapsed:
          ...
      ms = elapsed() * 1000
    """
    t0 = time.perf_counter()
    ok = False

    def elapsed() -> float:
        return max(0.0, time.perf_counter() - t0)

    try:
        yield elapsed
        ok = True
    finally:
        dt = elapsed()
        STAGE_DURATION_SECONDS.labels(stage=stage).observe(dt)
        if not ok and on_error:
            STAGE_ERRORS_TOTAL.labels(stage=stage, err=on_error).inc()


@dataclass(frozen=True)
class ServerTiming:
    # Map of name -> duration_ms
    items: dict[str, float]

    def header_value(self) -> str:
        parts: list[str] = []
        for k, v in self.items.items():
            name = "".join(ch for ch in str(k) if ch.isalnum() or ch in ("_", "-", "."))
            dur_ms = float(v)
            parts.append(f"{name};dur={dur_ms:.1f}")
        return ", ".join(parts)


def ensure_default_collectors_registered() -> None:
    """
    Ensure base process/platform collectors exist (idempotent best-effort).
    """
    if not _PROM_AVAILABLE:
        return
    try:
        # These raise ValueError if already registered; ignore.
        ProcessCollector(registry=REGISTRY)  # type: ignore[arg-type]
    except Exception:
        pass
    try:
        PlatformCollector(registry=REGISTRY)  # type: ignore[arg-type]
    except Exception:
        pass


def render_prometheus() -> tuple[bytes, str]:
    """
    Returns (body_bytes, content_type) for `/metrics`.
    """
    if _PROM_AVAILABLE:
        update_process_gauges()
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def process_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "pid": os.getpid(),
        "uptime_s": max(0.0, time.time() - _START_TIME),
        "psutil": _PSUTIL_AVAILABLE,
    }
    if not _PSUTIL_AVAILABLE:
        return snap
    try:
        p = psutil.Process(os.getpid())
        mi = p.memory_info()
        snap.update(
            {
                "rss_bytes": int(getattr(mi, "rss", 0)),
                "vms_bytes": int(getattr(mi, "vms", 0)),
                "threads": int(p.num_threads()),
            }
        )
        try:
            snap["open_fds"] = int(p.num_fds())
        except Exception:
            snap["open_fds"] = None
        # Non-blocking; value stabilizes after first call.
        snap["cpu_percent"] = float(p.cpu_percent(interval=None))
        try:
            snap["cpu_times"] = {k: float(v) for k, v in p.cpu_times()._asdict().items()}
        except Exception:
            pass
    except Exception:
        return snap
    return snap

