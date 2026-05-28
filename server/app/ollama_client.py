from __future__ import annotations

from dataclasses import dataclass
import time

import httpx

from .metrics import OLLAMA_ERRORS_TOTAL, OLLAMA_REQUEST_DURATION_SECONDS


OLLAMA_BASE = "http://127.0.0.1:11434/api"


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaChatResult:
    text: str
    model: str


@dataclass(frozen=True)
class OllamaEmbeddingResult:
    embedding: list[float]
    model: str


async def ollama_chat(*, model: str, user_text: str, system_prompt: str) -> OllamaChatResult:
    """
    Calls local-only Ollama chat endpoint.

    Security constraint for the thesis MVP:
    - We only ever call Ollama on loopback. No cloud base URL. No configurable host.
    """
    if not model or not isinstance(model, str):
        raise OllamaError("Invalid model")

    payload = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    }

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
            r = await client.post(f"{OLLAMA_BASE}/chat", json=payload)
            r.raise_for_status()
            data = r.json()
    except httpx.ConnectError as e:
        OLLAMA_ERRORS_TOTAL.labels(op="chat", err="connect").inc()
        raise OllamaError("Cannot connect to Ollama on 127.0.0.1:11434. Is Ollama running?") from e
    except httpx.HTTPStatusError as e:
        OLLAMA_ERRORS_TOTAL.labels(op="chat", err=f"http_{getattr(e.response,'status_code',0)}").inc()
        detail = e.response.text[:500] if e.response is not None else str(e)
        raise OllamaError(f"Ollama returned HTTP error: {detail}") from e
    except Exception as e:
        OLLAMA_ERRORS_TOTAL.labels(op="chat", err=type(e).__name__).inc()
        raise OllamaError(f"Ollama request failed: {e}") from e
    finally:
        OLLAMA_REQUEST_DURATION_SECONDS.labels(op="chat", model=model).observe(
            max(0.0, time.perf_counter() - t0)
        )

    try:
        text = data["message"]["content"]
    except Exception as e:
        raise OllamaError(f"Unexpected Ollama response shape: {str(data)[:500]}") from e

    return OllamaChatResult(text=text, model=model)


async def ollama_embed(*, model: str, text: str) -> OllamaEmbeddingResult:
    if not model or not isinstance(model, str):
        raise OllamaError("Invalid embedding model")
    if not isinstance(text, str):
        raise OllamaError("Invalid embedding text")

    payload = {"model": model, "prompt": text}
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
            r = await client.post(f"{OLLAMA_BASE}/embeddings", json=payload)
            r.raise_for_status()
            data = r.json()
    except httpx.ConnectError as e:
        OLLAMA_ERRORS_TOTAL.labels(op="embed", err="connect").inc()
        raise OllamaError("Cannot connect to Ollama on 127.0.0.1:11434. Is Ollama running?") from e
    except httpx.HTTPStatusError as e:
        OLLAMA_ERRORS_TOTAL.labels(op="embed", err=f"http_{getattr(e.response,'status_code',0)}").inc()
        detail = e.response.text[:500] if e.response is not None else str(e)
        raise OllamaError(
            "Ollama embeddings request failed. If the embedding model is missing, run: "
            f"ollama pull {model}. Details: {detail}"
        ) from e
    except Exception as e:
        OLLAMA_ERRORS_TOTAL.labels(op="embed", err=type(e).__name__).inc()
        raise OllamaError(f"Ollama embeddings request failed: {e}") from e
    finally:
        OLLAMA_REQUEST_DURATION_SECONDS.labels(op="embed", model=model).observe(
            max(0.0, time.perf_counter() - t0)
        )

    try:
        emb = data["embedding"]
        if not isinstance(emb, list) or not emb:
            raise TypeError("embedding is not a non-empty list")
        emb = [float(x) for x in emb]
    except Exception as e:
        raise OllamaError(f"Unexpected Ollama embeddings response shape: {str(data)[:500]}") from e

    return OllamaEmbeddingResult(embedding=emb, model=model)

