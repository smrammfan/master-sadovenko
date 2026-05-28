from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .config import Settings
from .ollama_client import OllamaError, ollama_embed
from .metrics import COUNT, RAG_BUILD_DURATION_SECONDS, RAG_INDEX_CHUNKS, RAG_INDEX_LOAD_DURATION_SECONDS


class RAGError(RuntimeError):
    pass


@dataclass(frozen=True)
class RAGChunk:
    chunk_id: str
    source: str
    text: str
    embedding: list[float]


@dataclass(frozen=True)
class RAGMatch:
    chunk_id: str
    source: str
    text: str
    score: float


_cached_indexes: dict[Path, dict] = {}


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _split_into_chunks(text: str, *, max_chars: int, overlap: int) -> list[str]:
    # Split by paragraphs, then stitch into chunks with overlap.
    paras = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""

    def flush():
        nonlocal buf
        s = buf.strip()
        if s:
            chunks.append(s)
        buf = ""

    for p in paras:
        if not buf:
            buf = p
            continue
        if len(buf) + 2 + len(p) <= max_chars:
            buf = buf + "\n\n" + p
        else:
            flush()
            buf = p
    flush()

    # If any chunk is still too large (e.g., a huge paragraph), hard-slice it.
    final_chunks: list[str] = []
    for c in chunks:
        if len(c) <= max_chars:
            final_chunks.append(c)
            continue
        start = 0
        while start < len(c):
            end = min(len(c), start + max_chars)
            final_chunks.append(c[start:end].strip())
            if end >= len(c):
                break
            start = max(0, end - overlap)

    # Remove tiny chunks.
    return [c for c in final_chunks if len(c) >= 50]


def _iter_doc_files(docs_dir: Path, *, glob_pattern: str | None = None) -> list[Path]:
    if not docs_dir.exists():
        return []
    out: list[Path] = []
    for p in sorted(docs_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
            if glob_pattern and not p.match(glob_pattern):
                continue
            out.append(p)
    return out


async def build_index(settings: Settings, *, language: str = "en") -> dict:
    t0 = time.perf_counter()
    docs_dir = settings.rag_docs_dir.resolve()
    index_path = settings.rag_index_path_for(language).resolve()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    docs_glob = settings.rag_doc_glob_for(language)

    files = _iter_doc_files(docs_dir, glob_pattern=docs_glob)
    if not files:
        raise RAGError(f"No RAG documents found in {docs_dir} for language={language}. Add matching .md/.txt files.")

    chunks: list[dict] = []
    chunk_counter = 0

    for f in files:
        text = _read_text_file(f)
        for c in _split_into_chunks(text, max_chars=settings.rag_chunk_chars, overlap=settings.rag_chunk_overlap):
            chunk_id = f"{f.name}:{chunk_counter}"
            chunk_counter += 1
            try:
                emb = await ollama_embed(model=settings.ollama_embed_model, text=c)
            except OllamaError as e:
                raise RAGError(str(e)) from e

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": str(f.relative_to(docs_dir)),
                    "text": c,
                    "embedding": emb.embedding,
                }
            )

    index = {
        "version": 1,
        "created_at_unix": int(time.time()),
        "embed_model": settings.ollama_embed_model,
        "language": language,
        "docs_dir": str(docs_dir),
        "docs_glob": docs_glob,
        "chunk_chars": settings.rag_chunk_chars,
        "chunk_overlap": settings.rag_chunk_overlap,
        "chunks": chunks,
    }

    index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    try:
        COUNT.labels(kind="rag_index_chunks").observe(len(chunks))
        RAG_INDEX_CHUNKS.set(len(chunks))
    except Exception:
        pass
    RAG_BUILD_DURATION_SECONDS.observe(max(0.0, time.perf_counter() - t0))
    return index


async def load_or_build_index(settings: Settings, *, language: str = "en") -> dict:
    index_path = settings.rag_index_path_for(language).resolve()
    if index_path in _cached_indexes:
        return _cached_indexes[index_path]

    if index_path.exists():
        t0 = time.perf_counter()
        data = json.loads(index_path.read_text(encoding="utf-8"))
        RAG_INDEX_LOAD_DURATION_SECONDS.observe(max(0.0, time.perf_counter() - t0))
        _cached_indexes[index_path] = data
        try:
            RAG_INDEX_CHUNKS.set(len(data.get("chunks", []) or []))
        except Exception:
            pass
        return data

    data = await build_index(settings, language=language)
    _cached_indexes[index_path] = data
    try:
        RAG_INDEX_CHUNKS.set(len(data.get("chunks", []) or []))
    except Exception:
        pass
    return data


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


_token_re = re.compile(r"[0-9A-Za-zА-Яа-яІіЇїЄєҐґ']+", re.UNICODE)


def _tokenize(s: str) -> set[str]:
    normalized = (s or "").replace("’", "'").replace("`", "'")
    return {m.group(0).lower() for m in _token_re.finditer(normalized)}


def _keyword_score(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    t = _tokenize(text)
    if not t:
        return 0.0
    overlap = len(query_tokens & t)
    return overlap / max(1, len(query_tokens))


async def retrieve(settings: Settings, query: str, *, language: str = "en") -> list[RAGMatch]:
    idx = await load_or_build_index(settings, language=language)
    chunks = idx.get("chunks", [])
    if not chunks:
        return []

    try:
        q_emb = await ollama_embed(model=settings.ollama_embed_model, text=query)
    except OllamaError as e:
        raise RAGError(str(e)) from e

    q = np.asarray(q_emb.embedding, dtype=np.float32)
    q_tokens = _tokenize(query)

    scored: list[RAGMatch] = []
    for c in chunks:
        emb = c.get("embedding")
        if not emb:
            continue
        v = np.asarray(emb, dtype=np.float32)
        cos = _cosine_sim(q, v)
        kw = _keyword_score(q_tokens, str(c.get("text", "")))
        # Hybrid score: embeddings + lexical overlap (helps for numeric facts like tuition/cost).
        score = 0.85 * cos + 0.15 * kw
        if math.isfinite(score):
            scored.append(
                RAGMatch(
                    chunk_id=str(c.get("chunk_id", "")),
                    source=str(c.get("source", "")),
                    text=str(c.get("text", "")),
                    score=score,
                )
            )

    scored.sort(key=lambda m: m.score, reverse=True)
    filtered = [m for m in scored if m.score >= settings.rag_min_score][: settings.rag_top_k]
    return filtered


def format_context(matches: list[RAGMatch]) -> str:
    if not matches:
        return ""
    parts: list[str] = []
    for m in matches:
        # Keep context clean for natural answers: no scores/IDs/URLs metadata.
        parts.append(m.text.strip())
    return "\n\n-----\n\n".join(parts)

