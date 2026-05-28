from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InteractionLogEvent:
    ts_unix: int
    endpoint: str  # "chat" | "voice"
    request_id: str | None
    eval_case_id: str | None
    transcript: str
    answer: str
    model: str | None
    language: str | None
    context_mode: str | None
    timings_ms: dict[str, float] | None
    rag_sources: list[str] | None
    ok: bool
    err: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts_unix": self.ts_unix,
            "endpoint": self.endpoint,
            "request_id": self.request_id,
            "eval_case_id": self.eval_case_id,
            "transcript": self.transcript,
            "answer": self.answer,
            "model": self.model,
            "language": self.language,
            "context_mode": self.context_mode,
            "timings_ms": self.timings_ms,
            "rag_sources": self.rag_sources,
            "ok": self.ok,
            "err": self.err,
        }


def _rotate_if_too_large(path: Path, *, max_bytes: int) -> None:
    try:
        if not path.exists():
            return
        if path.stat().st_size <= max_bytes:
            return
        rotated = path.with_suffix(path.suffix + ".1")
        # best-effort: overwrite old rotation
        if rotated.exists():
            rotated.unlink(missing_ok=True)  # py>=3.8
        path.rename(rotated)
    except Exception:
        return


def append_interaction_log(
    *,
    log_path: Path,
    event: InteractionLogEvent,
    max_bytes: int = 20 * 1024 * 1024,
) -> None:
    """
    Append a JSONL event to `log_path`.
    Best-effort: never raises.
    """
    try:
        log_path = log_path.resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _rotate_if_too_large(log_path, max_bytes=max_bytes)

        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.write("\n")
    except Exception:
        return


def default_log_path() -> Path:
    # Keep logs in data/ so they’re easy to find + include in thesis appendix.
    return Path(__file__).resolve().parents[2] / "data" / "logs" / "interactions.jsonl"


def now_unix() -> int:
    return int(time.time())

