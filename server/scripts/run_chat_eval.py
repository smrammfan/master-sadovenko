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
DEFAULT_DATASET = ROOT / "data" / "eval" / "chat_eval_cases.json"
DEFAULT_RESULTS_ROOT = ROOT / "data" / "eval" / "results"
DEFAULT_RAG_INDEX = ROOT / "data" / "rag" / "index_en.json"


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


def _contains(answer_norm: str, needle: str) -> bool:
    return _normalize(needle) in answer_norm


def _score_case(case: dict[str, Any], *, answer: str, status_code: int) -> dict[str, Any]:
    answer_norm = _normalize(answer)
    checks: list[dict[str, Any]] = []
    automatic_pass = status_code == 200

    for needle in case.get("required_all", []):
        passed = _contains(answer_norm, needle)
        checks.append({"type": "required_all", "needle": needle, "passed": passed})
        automatic_pass = automatic_pass and passed

    for group in case.get("required_any", []):
        variants = [str(item) for item in group]
        passed = any(_contains(answer_norm, variant) for variant in variants)
        checks.append({"type": "required_any", "variants": variants, "passed": passed})
        automatic_pass = automatic_pass and passed

    for needle in case.get("forbidden_any", []):
        passed = not _contains(answer_norm, needle)
        checks.append({"type": "forbidden_any", "needle": needle, "passed": passed})
        automatic_pass = automatic_pass and passed

    return {
        "automatic_pass": automatic_pass,
        "checks": checks,
    }


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 1)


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


def _context_modes() -> tuple[str, str]:
    return ("rag", "full_context")


def _metric_values(rows: list[dict[str, Any]], metric_name: str) -> list[float]:
    return [
        float(row["metrics_ms"].get(metric_name, 0.0))
        for row in rows
        if row["status_code"] == 200 and row["metrics_ms"] and metric_name in row["metrics_ms"]
    ]


def _metrics_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    return {
        metric_name: _safe_stats(_metric_values(rows, metric_name))
        for metric_name in ("rag_ms", "llm_ms", "total_ms")
    }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "runs_total": len(results),
        "success_total": sum(1 for row in results if row["status_code"] == 200),
        "automatic_pass_total": sum(1 for row in results if row["automatic_pass"]),
        "automatic_pass_rate": round(
            sum(1 for row in results if row["automatic_pass"]) / max(1, len(results)),
            4,
        ),
        "by_context_mode": {},
        "by_context_mode_and_category": {},
    }

    grouped_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped_mode_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        mode = row["context_mode"]
        category = row["category"]
        grouped_mode[mode].append(row)
        grouped_mode_cat[f"{mode}:{category}"].append(row)

    for mode, rows in grouped_mode.items():
        successful = [row for row in rows if row["status_code"] == 200]
        summary["by_context_mode"][mode] = {
            "runs": len(rows),
            "success_total": len(successful),
            "automatic_pass_total": sum(1 for row in rows if row["automatic_pass"]),
            "automatic_pass_rate": round(
                sum(1 for row in rows if row["automatic_pass"]) / max(1, len(rows)),
                4,
            ),
            "avg_rag_ms": _safe_mean(
                [float(row["metrics_ms"].get("rag_ms", 0.0)) for row in successful if row["metrics_ms"]]
            ),
            "avg_llm_ms": _safe_mean(
                [float(row["metrics_ms"].get("llm_ms", 0.0)) for row in successful if row["metrics_ms"]]
            ),
            "avg_total_ms": _safe_mean(
                [float(row["metrics_ms"].get("total_ms", 0.0)) for row in successful if row["metrics_ms"]]
            ),
            "metrics_ms": _metrics_summary(rows),
        }

    for key, rows in grouped_mode_cat.items():
        mode, category = key.split(":", 1)
        successful = [row for row in rows if row["status_code"] == 200]
        summary["by_context_mode_and_category"][key] = {
            "context_mode": mode,
            "category": category,
            "runs": len(rows),
            "success_total": len(successful),
            "automatic_pass_total": sum(1 for row in rows if row["automatic_pass"]),
            "automatic_pass_rate": round(
                sum(1 for row in rows if row["automatic_pass"]) / max(1, len(rows)),
                4,
            ),
            "avg_total_ms": _safe_mean(
                [float(row["metrics_ms"].get("total_ms", 0.0)) for row in successful if row["metrics_ms"]]
            ),
            "metrics_ms": _metrics_summary(rows),
        }

    return summary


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


def _load_rag_index_metadata(index_path: Path) -> dict[str, Any] | None:
    if not index_path.exists():
        return None
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"path": str(index_path), "error": str(exc)}

    chunks = data.get("chunks") or []
    return {
        "path": str(index_path),
        "version": data.get("version"),
        "created_at_unix": data.get("created_at_unix"),
        "embed_model": data.get("embed_model"),
        "chunk_chars": data.get("chunk_chars"),
        "chunk_overlap": data.get("chunk_overlap"),
        "chunk_count": len(chunks),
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


def _fmt_stat(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.1f}"


def _summary_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    dataset_meta = payload["dataset"]
    rag_index_meta = payload.get("rag_index")
    observed_models = payload.get("observed_models") or []

    lines = [
        "# Chat Evaluation Summary",
        "",
        "## Run metadata",
        "",
        f"- Generated at: {payload['generated_at']}",
        f"- API base: {payload['api_base']}",
        f"- Dataset: {dataset_meta['path']}",
        f"- Dataset version: {dataset_meta['version']}",
        f"- Dataset cases: {dataset_meta['case_count']}",
        f"- Repeat count: {payload['repeat']}",
        f"- Language: {payload.get('language', '-')}",
        f"- Observed models: {', '.join(observed_models) if observed_models else '-'}",
        "",
        "### Dataset category counts",
        "",
        f"- Total runs: {summary['runs_total']}",
        f"- Successful HTTP responses: {summary['success_total']}",
        f"- Automatic pass total: {summary['automatic_pass_total']}",
        f"- Automatic pass rate: {summary['automatic_pass_rate']:.2%}",
        "",
        "## By context mode",
        "",
        "| category | count |",
        "|---|---:|",
    ]

    for category, count in dataset_meta["category_counts"].items():
        lines.append(f"| {category} | {count} |")

    if rag_index_meta:
        lines.extend(
            [
                "",
                "### RAG index metadata",
                "",
                f"- Index path: {rag_index_meta.get('path', '-')}",
                f"- Embed model: {rag_index_meta.get('embed_model', '-')}",
                f"- Chunk chars: {rag_index_meta.get('chunk_chars', '-')}",
                f"- Chunk overlap: {rag_index_meta.get('chunk_overlap', '-')}",
                f"- Chunk count: {rag_index_meta.get('chunk_count', '-')}",
            ]
        )
        if rag_index_meta.get("warning"):
            lines.append(f"- Warning: {rag_index_meta['warning']}")
        if rag_index_meta.get("error"):
            lines.append(f"- Error: {rag_index_meta['error']}")

    runtime_meta = payload.get("runtime")
    if runtime_meta:
        lines.extend(
            [
                "",
                "### Runtime metadata",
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
            "## By context mode",
            "",
            "| context_mode | runs | pass rate | avg total_ms | median total_ms | std total_ms | avg llm_ms | avg rag_ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for mode in sorted(summary["by_context_mode"]):
        row = summary["by_context_mode"][mode]
        total_stats = row["metrics_ms"]["total_ms"]
        llm_stats = row["metrics_ms"]["llm_ms"]
        rag_stats = row["metrics_ms"]["rag_ms"]
        lines.append(
            "| {mode} | {runs} | {rate:.2%} | {total_mean} | {total_median} | {total_stdev} | {llm_mean} | {rag_mean} |".format(
                mode=mode,
                runs=row["runs"],
                rate=row["automatic_pass_rate"],
                total_mean=_fmt_stat(total_stats["mean"]),
                total_median=_fmt_stat(total_stats["median"]),
                total_stdev=_fmt_stat(total_stats["stdev"]),
                llm_mean=_fmt_stat(llm_stats["mean"]),
                rag_mean=_fmt_stat(rag_stats["mean"]),
            )
        )

    lines.extend(
        [
            "",
            "## By context mode and category",
            "",
            "| context_mode | category | runs | pass rate | avg total_ms | median total_ms |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )

    for key in sorted(summary["by_context_mode_and_category"]):
        row = summary["by_context_mode_and_category"][key]
        total_stats = row["metrics_ms"]["total_ms"]
        lines.append(
            "| {mode} | {category} | {runs} | {rate:.2%} | {total_mean} | {total_median} |".format(
                mode=row["context_mode"],
                category=row["category"],
                runs=row["runs"],
                rate=row["automatic_pass_rate"],
                total_mean=_fmt_stat(total_stats["mean"]),
                total_median=_fmt_stat(total_stats["median"]),
            )
        )

    return "\n".join(lines) + "\n"


def _write_manual_review_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case_id",
        "context_mode",
        "category",
        "question",
        "automatic_pass",
        "status_code",
        "answer",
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
                    "context_mode": row["context_mode"],
                    "category": row["category"],
                    "question": row["question"],
                    "automatic_pass": row["automatic_pass"],
                    "status_code": row["status_code"],
                    "answer": row["answer"],
                    "manual_factuality": "",
                    "manual_completeness": "",
                    "manual_hallucination_risk": "",
                    "manual_notes": "",
                }
            )


def _load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Dataset at {path} has no cases")
    return data


def _post_chat(
    client: httpx.Client,
    *,
    api_base: str,
    question: str,
    context_mode: str,
    case_id: str,
    language: str,
) -> httpx.Response:
    return client.post(
        f"{api_base.rstrip('/')}/v1/chat",
        json={
            "text": question,
            "context_mode": context_mode,
            "eval_case_id": case_id,
            "language": language,
        },
    )


def run_eval(
    *,
    api_base: str,
    dataset_path: Path,
    output_dir: Path,
    repeat: int,
    timeout_s: float,
    pause_s: float,
    rag_index_path: Path,
    language: str,
) -> dict[str, Any]:
    dataset = _load_dataset(dataset_path)
    cases = dataset["cases"]
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    runtime_metadata: dict[str, Any] | None = None

    with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
        runtime_metadata = _fetch_runtime_metadata(client, api_base)
        for case in cases:
            case_id = str(case["id"])
            question = str(case["question"])
            category = str(case["category"])
            for context_mode in _context_modes():
                for attempt in range(1, repeat + 1):
                    started_at = datetime.now(timezone.utc).isoformat()
                    response = None
                    body: dict[str, Any] | None = None
                    raw_text = ""
                    error_text = None
                    try:
                        response = _post_chat(
                            client,
                            api_base=api_base,
                            question=question,
                            context_mode=context_mode,
                            case_id=case_id,
                            language=language,
                        )
                        raw_text = response.text
                        try:
                            body = response.json()
                        except Exception:
                            body = None
                    except Exception as exc:
                        error_text = str(exc)

                    status_code = response.status_code if response is not None else 0
                    answer = ""
                    model = None
                    metrics_ms: dict[str, Any] = {}
                    rag = []
                    returned_context_mode = context_mode
                    returned_case_id = case_id
                    if body:
                        answer = str(body.get("answer", "") or "")
                        model = body.get("model")
                        metrics_ms = body.get("metrics_ms") or {}
                        rag = body.get("rag") or []
                        returned_context_mode = str(body.get("context_mode", context_mode) or context_mode)
                        returned_case_id = str(body.get("eval_case_id", case_id) or case_id)

                    score = _score_case(case, answer=answer, status_code=status_code)
                    results.append(
                        {
                            "case_id": case_id,
                            "category": category,
                            "question": question,
                            "language": language,
                            "attempt": attempt,
                            "context_mode": returned_context_mode,
                            "eval_case_id": returned_case_id,
                            "started_at": started_at,
                            "status_code": status_code,
                            "answer": answer,
                            "model": model,
                            "metrics_ms": metrics_ms,
                            "rag": rag,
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
        "language": language,
        "rag_index": _load_rag_index_metadata(rag_index_path),
        "runtime": runtime_metadata,
        "observed_models": sorted({str(row["model"]) for row in results if row.get("model")}),
        "results": results,
        "summary": summary,
    }

    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(_summary_markdown(payload), encoding="utf-8")
    _write_manual_review_csv(output_dir / "manual_review.csv", results)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run text-only RAG vs full-context evaluation against /v1/chat.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000", help="Base URL of the running backend.")
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path to the evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_ROOT / _utc_timestamp()),
        help="Directory where results.json, summary.json, summary.md, and manual_review.csv will be written.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="How many times to run each case in each mode.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=0.0,
        help="Optional pause between requests to reduce local resource contention.",
    )
    parser.add_argument(
        "--rag-index",
        default=str(DEFAULT_RAG_INDEX),
        help="Path to the local RAG index JSON for recording experiment metadata.",
    )
    parser.add_argument(
        "--language",
        default="en",
        choices=("en", "uk"),
        help="Request language sent to /v1/chat. Use a matching-language dataset for comparison runs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    rag_index_path = Path(args.rag_index).resolve()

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
        rag_index_path=rag_index_path,
        language=args.language,
    )
    summary = payload["summary"]
    print(f"Wrote evaluation outputs to {output_dir}")
    print(f"Observed models: {', '.join(payload['observed_models']) if payload['observed_models'] else '-'}")
    print(
        "Automatic pass rate: "
        f"{summary['automatic_pass_total']}/{summary['runs_total']} "
        f"({summary['automatic_pass_rate']:.2%})"
    )
    for mode in sorted(summary["by_context_mode"]):
        row = summary["by_context_mode"][mode]
        print(
            f"{mode}: pass_rate={row['automatic_pass_rate']:.2%}, "
            f"avg_rag_ms={row['avg_rag_ms']}, avg_llm_ms={row['avg_llm_ms']}, avg_total_ms={row['avg_total_ms']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
