from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel


class STTError(RuntimeError):
    pass


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str | None


_model: WhisperModel | None = None
_model_size: str | None = None
_download_root: Path | None = None


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise STTError("ffmpeg is required for STT. Install it (macOS): brew install ffmpeg")
    return ffmpeg


def _ensure_model(*, model_size: str, download_root: Path) -> WhisperModel:
    global _model, _model_size, _download_root
    dr = download_root.resolve()
    if _model is not None and _model_size == model_size and _download_root == dr:
        return _model

    # CPU works everywhere for MVP; faster on GPU if available.
    dr.mkdir(parents=True, exist_ok=True)
    try:
        # If already downloaded, force offline mode to avoid any Hugging Face network calls.
        expected_repo_dir = dr / f"models--Systran--faster-whisper-{model_size}"
        local_only = expected_repo_dir.exists()

        _model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(dr),
            local_files_only=local_only,
        )
    except Exception as e:
        raise STTError(
            "Failed to load/download Whisper model. "
            "If this is the first run, ensure network access for the model download, "
            f"or pre-download it into {dr}."
        ) from e

    _model_size = model_size
    _download_root = dr
    return _model


def convert_to_wav_16k_mono(*, input_path: Path, output_path: Path) -> None:
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(output_path),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or e.stdout or "").strip()
        raise STTError(f"ffmpeg failed to convert audio: {err[:400]}") from e


def transcribe_file(
    *,
    wav_path: Path,
    model_size: str,
    download_root: Path,
    language: str | None = None,
) -> TranscriptionResult:
    model = _ensure_model(model_size=model_size, download_root=download_root)

    lang = (language or "").strip()
    if lang.lower() in {"", "auto", "none"}:
        lang = ""

    segments, info = model.transcribe(
        str(wav_path),
        language=(lang or None),
        vad_filter=True,
        beam_size=5,
    )

    parts: list[str] = []
    for seg in segments:
        t = (seg.text or "").strip()
        if t:
            parts.append(t)

    text = " ".join(parts).strip()
    detected = getattr(info, "language", None)
    return TranscriptionResult(text=text, language=detected)

