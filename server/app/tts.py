from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class TTSError(RuntimeError):
    pass


@dataclass(frozen=True)
class TTSResult:
    wav_path: Path


def _require_piper(piper_bin: str) -> str:
    exe = shutil.which(piper_bin) if piper_bin else None
    if not exe:
        raise TTSError(
            f"Piper binary '{piper_bin}' not found. "
            "Install it with: cd server && source .venv/bin/activate && pip install piper-tts"
        )
    return exe


def synthesize_wav(
    *,
    text: str,
    out_wav_path: Path,
    piper_bin: str,
    voice_onnx: Path,
) -> TTSResult:
    if not isinstance(text, str) or not text.strip():
        raise TTSError("Empty TTS text")

    voice_onnx = voice_onnx.resolve()
    voice_json = Path(str(voice_onnx) + ".json")
    if voice_onnx.suffix != ".onnx":
        raise TTSError("Piper voice model must be a .onnx file")
    if not voice_onnx.exists():
        raise TTSError(f"Missing Piper voice model: {voice_onnx}")
    if not voice_json.exists():
        raise TTSError(f"Missing Piper voice config: {voice_json}")

    exe = _require_piper(piper_bin)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        exe,
        "--model",
        str(voice_onnx),
        "--output_file",
        str(out_wav_path),
    ]

    try:
        subprocess.run(
            cmd,
            input=text.strip() + "\n",
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        err = (e.stderr or e.stdout or "").strip()
        raise TTSError(f"Piper failed: {err[:600]}") from e

    if not out_wav_path.exists():
        raise TTSError("Piper did not produce output wav")

    return TTSResult(wav_path=out_wav_path)

