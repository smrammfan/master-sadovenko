from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "data" / "eval" / "voice_eval_cases.template.json"
DEFAULT_RESULTS_ROOT = ROOT / "data" / "eval" / "results"


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _normalize(text: str) -> str:
    s = (text or "").lower()
    for old, new in {
        "\u2019": "'",
        "\u2018": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }.items():
        s = s.replace(old, new)
    return " ".join(s.split())


def _contains(text_norm: str, needle: str) -> bool:
    return _normalize(needle) in text_norm


def _safe_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "stdev": None,
        }
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 1),
        "median": round(statistics.median(values), 1),
        "min": round(min(values), 1),
        "max": round(max(values), 1),
        "stdev": round(statistics.stdev(values), 1) if len(values) > 1 else 0.0,
    }


def _run_checks(case: dict[str, Any], *, text: str, prefix: str) -> tuple[bool, list[dict[str, Any]]]:
    text_norm = _normalize(text)
    checks: list[dict[str, Any]] = []
    automatic_pass = True

    for needle in case.get(f"{prefix}_required_all", []):
        passed = _contains(text_norm, needle)
        checks.append({"target": prefix, "type": "required_all", "needle": needle, "passed": passed})
        automatic_pass = automatic_pass and passed

    for group in case.get(f"{prefix}_required_any", []):
        variants = [str(item) for item in group]
        passed = any(_contains(text_norm, variant) for variant in variants)
        checks.append({"target": prefix, "type": "required_any", "variants": variants, "passed": passed})
        automatic_pass = automatic_pass and passed

    for needle in case.get(f"{prefix}_forbidden_any", []):
        passed = not _contains(text_norm, needle)
        checks.append({"target": prefix, "type": "forbidden_any", "needle": needle, "passed": passed})
        automatic_pass = automatic_pass and passed

    return automatic_pass, checks


def _score_case(
    case: dict[str, Any],
    *,
    transcript: str,
    answer: str,
    status_code: int,
    metrics_ms: dict[str, Any],
    audio_url: str | None,
) -> dict[str, Any]:
    transcript_pass, transcript_checks = _run_checks(case, text=transcript, prefix="transcript")
    answer_pass, answer_checks = _run_checks(case, text=answer, prefix="answer")
    automatic_pass = status_code == 200 and transcript_pass and answer_pass and bool(audio_url)

    max_total_ms = case.get("max_total_ms")
    total_ms = metrics_ms.get("total_ms")
    if max_total_ms is not None:
        within_limit = isinstance(total_ms, (int, float)) and float(total_ms) <= float(max_total_ms)
        automatic_pass = automatic_pass and within_limit
        answer_checks.append(
            {
                "target": "metrics",
                "type": "max_total_ms",
                "limit": max_total_ms,
                "observed": total_ms,
                "passed": within_limit,
            }
        )

    answer_checks.append(
        {
            "target": "tts",
            "type": "audio_url_present",
            "passed": bool(audio_url),
        }
    )

    return {
        "automatic_pass": automatic_pass,
        "checks": transcript_checks + answer_checks,
    }


def _metric_values(rows: list[dict[str, Any]], metric_name: str) -> list[float]:
    return [
        float(row["metrics_ms"].get(metric_name, 0.0))
        for row in rows
        if row["status_code"] == 200 and row["metrics_ms"] and metric_name in row["metrics_ms"]
    ]


def _metrics_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    return {
        metric_name: _safe_stats(_metric_values(rows, metric_name))
        for metric_name in ("convert_ms", "stt_ms", "rag_ms", "llm_ms", "tts_ms", "total_ms")
    }


def _fmt_stat(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.1f}"


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "runs_total": len(results),
        "success_total": sum(1 for row in results if row["status_code"] == 200),
        "automatic_pass_total": sum(1 for row in results if row["automatic_pass"]),
        "automatic_pass_rate": round(
            sum(1 for row in results if row["automatic_pass"]) / max(1, len(results)),
            4,
        ),
        "by_category": {},
    }

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[row["category"]].append(row)

    for category, rows in grouped.items():
        summary["by_category"][category] = {
            "runs": len(rows),
            "success_total": sum(1 for row in rows if row["status_code"] == 200),
            "automatic_pass_total": sum(1 for row in rows if row["automatic_pass"]),
            "automatic_pass_rate": round(
                sum(1 for row in rows if row["automatic_pass"]) / max(1, len(rows)),
                4,
            ),
            "metrics_ms": _metrics_summary(rows),
        }

    return summary


def _load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Dataset at {path} has no cases")
    return data


def _dataset_metadata(dataset: dict[str, Any], dataset_path: Path) -> dict[str, Any]:
    cases = dataset["cases"]
    category_counts: dict[str, int] = defaultdict(int)
    for case in cases:
        category_counts[str(case["category"])] += 1
    return {
        "path": str(dataset_path),
        "version": dataset.get("version"),
        "description": dataset.get("description"),
        "case_count": len(cases),
        "category_counts": dict(sorted(category_counts.items())),
    }


def _fetch_runtime_metadata(client: httpx.Client, api_base: str) -> dict[str, Any] | None:
    try:
        response = client.get(f"{api_base.rstrip('/')}/metrics-summary")
        response.raise_for_status()
        body = response.json()
        if isinstance(body, dict):
            body.pop("recent", None)
            return body
        return {"warning": "metrics-summary returned a non-object response"}
    except Exception as exc:
        return {"warning": f"Could not fetch /metrics-summary: {exc}"}


def _summary_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    dataset_meta = payload["dataset"]
    runtime_meta = payload.get("runtime") or {}

    lines = [
        "# Voice Evaluation Summary",
        "",
        "## Run metadata",
        "",
        f"- Generated at: {payload['generated_at']}",
        f"- API base: {payload['api_base']}",
        f"- Dataset: {dataset_meta['path']}",
        f"- Dataset version: {dataset_meta['version']}",
        f"- Dataset cases: {dataset_meta['case_count']}",
        f"- Repeat count: {payload['repeat']}",
        "",
        "## Dataset categories",
        "",
        "| category | count |",
        "|---|---:|",
    ]

    for category, count in dataset_meta["category_counts"].items():
        lines.append(f"| {category} | {count} |")

    if runtime_meta:
        lines.extend(
            [
                "",
                "## Runtime metadata",
                "",
                f"- Ollama model: {runtime_meta.get('config', {}).get('ollama_model', '-')}",
                f"- Embed model: {runtime_meta.get('config', {}).get('ollama_embed_model', '-')}",
                f"- Whisper model size: {runtime_meta.get('config', {}).get('whisper_model_size', '-')}",
                f"- RAG top-k: {runtime_meta.get('config', {}).get('rag_top_k', '-')}",
                f"- RAG min score: {runtime_meta.get('config', {}).get('rag_min_score', '-')}",
            ]
        )
        if runtime_meta.get("warning"):
            lines.append(f"- Warning: {runtime_meta['warning']}")

    lines.extend(
        [
            "",
            "## Overall results",
            "",
            f"- Total runs: {summary['runs_total']}",
            f"- Successful HTTP responses: {summary['success_total']}",
            f"- Automatic pass total: {summary['automatic_pass_total']}",
            f"- Automatic pass rate: {summary['automatic_pass_rate']:.2%}",
            "",
            "## By category",
            "",
            "| category | runs | pass rate | avg stt_ms | avg llm_ms | avg total_ms | median total_ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for category in sorted(summary["by_category"]):
        row = summary["by_category"][category]
        lines.append(
            "| {category} | {runs} | {rate:.2%} | {stt_mean} | {llm_mean} | {total_mean} | {total_median} |".format(
                category=category,
                runs=row["runs"],
                rate=row["automatic_pass_rate"],
                stt_mean=_fmt_stat(row["metrics_ms"]["stt_ms"]["mean"]),
                llm_mean=_fmt_stat(row["metrics_ms"]["llm_ms"]["mean"]),
                total_mean=_fmt_stat(row["metrics_ms"]["total_ms"]["mean"]),
                total_median=_fmt_stat(row["metrics_ms"]["total_ms"]["median"]),
            )
        )

    return "\n".join(lines) + "\n"


def _write_manual_review_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case_id",
        "category",
        "prompt_text",
        "audio_path",
        "automatic_pass",
        "status_code",
        "transcript",
        "answer",
        "language",
        "manual_stt_quality",
        "manual_factuality",
        "manual_completeness",
        "manual_hallucination_risk",
        "manual_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "category": row["category"],
                    "prompt_text": row["prompt_text"],
                    "audio_path": row["audio_path"],
                    "automatic_pass": row["automatic_pass"],
                    "status_code": row["status_code"],
                    "transcript": row["transcript"],
                    "answer": row["answer"],
                    "language": row["language"],
                    "manual_stt_quality": "",
                    "manual_factuality": "",
                    "manual_completeness": "",
                    "manual_hallucination_risk": "",
                    "manual_notes": "",
                }
            )


def _resolve_audio_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def run_eval(
    *,
    api_base: str,
    dataset_path: Path,
    output_dir: Path,
    repeat: int,
    timeout_s: float,
    pause_s: float,
) -> dict[str, Any]:
    dataset = _load_dataset(dataset_path)
    cases = dataset["cases"]
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
        runtime_metadata = _fetch_runtime_metadata(client, api_base)
        for case in cases:
            case_id = str(case["id"])
            category = str(case["category"])
            audio_path = _resolve_audio_path(str(case["audio_path"]))
            prompt_text = str(case.get("prompt_text", "") or "")
            for attempt in range(1, repeat + 1):
                started_at = datetime.now(timezone.utc).isoformat()
                response = None
                body: dict[str, Any] | None = None
                raw_text = ""
                error_text = None
                requested_language = str(case.get("language", "") or "").strip().lower() or None

                try:
                    audio_bytes = audio_path.read_bytes()
                    response = client.post(
                        f"{api_base.rstrip('/')}/v1/voice",
                        files={"audio": (audio_path.name, audio_bytes, "audio/wav")},
                        data={"language": requested_language} if requested_language else None,
                    )
                    raw_text = response.text
                    try:
                        body = response.json()
                    except Exception:
                        body = None
                except Exception as exc:
                    error_text = str(exc)

                status_code = response.status_code if response is not None else 0
                transcript = ""
                answer = ""
                language = None
                metrics_ms: dict[str, Any] = {}
                rag = []
                audio_url = None
                if body:
                    transcript = str(body.get("transcript", "") or "")
                    answer = str(body.get("answer", "") or "")
                    language = body.get("language")
                    metrics_ms = body.get("metrics_ms") or {}
                    rag = body.get("rag") or []
                    audio_url = body.get("audio_url")

                score = _score_case(
                    case,
                    transcript=transcript,
                    answer=answer,
                    status_code=status_code,
                    metrics_ms=metrics_ms,
                    audio_url=audio_url,
                )
                results.append(
                    {
                        "case_id": case_id,
                        "category": category,
                        "prompt_text": prompt_text,
                        "audio_path": str(audio_path),
                        "requested_language": requested_language,
                        "attempt": attempt,
                        "started_at": started_at,
                        "status_code": status_code,
                        "transcript": transcript,
                        "answer": answer,
                        "language": language,
                        "metrics_ms": metrics_ms,
                        "rag": rag,
                        "audio_url": audio_url,
                        "automatic_pass": score["automatic_pass"],
                        "checks": score["checks"],
                        "error": error_text,
                        "raw_response_text": raw_text if not body else None,
                    }
                )
                if pause_s > 0:
                    time.sleep(pause_s)

    summary = _summarize(results)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api_base": api_base,
        "dataset": _dataset_metadata(dataset, dataset_path),
        "repeat": repeat,
        "runtime": runtime_metadata,
        "results": results,
        "summary": summary,
    }

    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(_summary_markdown(payload), encoding="utf-8")
    _write_manual_review_csv(output_dir / "manual_review.csv", results)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeatable voice evaluation against /v1/voice.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000", help="Base URL of the running backend.")
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path to the voice evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_ROOT / _utc_timestamp()),
        help="Directory where results.json, summary.json, summary.md, and manual_review.csv will be written.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="How many times to run each case.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=0.0,
        help="Optional pause between requests to reduce local resource contention.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()

    if args.repeat < 1:
        print("--repeat must be at least 1", file=sys.stderr)
        return 2
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 2

    payload = run_eval(
        api_base=args.api_base,
        dataset_path=dataset_path,
        output_dir=output_dir,
        repeat=args.repeat,
        timeout_s=args.timeout,
        pause_s=args.pause_seconds,
    )
    summary = payload["summary"]
    print(f"Wrote evaluation outputs to {output_dir}")
    print(
        "Automatic pass rate: "
        f"{summary['automatic_pass_total']}/{summary['runs_total']} "
        f"({summary['automatic_pass_rate']:.2%})"
    )
    for category in sorted(summary["by_category"]):
        row = summary["by_category"][category]
        print(
            f"{category}: pass_rate={row['automatic_pass_rate']:.2%}, "
            f"avg_stt_ms={row['metrics_ms']['stt_ms']['mean']}, "
            f"avg_llm_ms={row['metrics_ms']['llm_ms']['mean']}, "
            f"avg_total_ms={row['metrics_ms']['total_ms']['mean']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
