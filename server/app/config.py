from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    allowed_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000",
        validation_alias="ALLOWED_ORIGINS",
    )

    @property
    def allowed_origins_list(self) -> list[str]:
        s = (self.allowed_origins or "").strip()
        if not s:
            return []
        if s.startswith("["):
            return [str(x).strip() for x in json.loads(s) if str(x).strip()]
        return [item.strip() for item in s.split(",") if item.strip()]

    ollama_model: str = Field(default="llama3.2:3b", validation_alias="OLLAMA_MODEL")
    ollama_embed_model: str = Field(default="nomic-embed-text", validation_alias="OLLAMA_EMBED_MODEL")
    default_language: str = Field(default="en", validation_alias="DEFAULT_LANGUAGE")

    rag_docs_dir: Path = Field(default=Path("../data/itstep_kb"), validation_alias="RAG_DOCS_DIR")
    rag_index_path: Path = Field(default=Path("../data/rag/index_en.json"), validation_alias="RAG_INDEX_PATH")
    rag_index_path_en: Path = Field(default=Path("../data/rag/index_en.json"), validation_alias="RAG_INDEX_PATH_EN")
    rag_index_path_uk: Path = Field(default=Path("../data/rag/index_uk.json"), validation_alias="RAG_INDEX_PATH_UK")
    rag_top_k: int = Field(default=4, validation_alias="RAG_TOP_K")
    rag_min_score: float = Field(default=0.20, validation_alias="RAG_MIN_SCORE")
    rag_chunk_chars: int = Field(default=900, validation_alias="RAG_CHUNK_CHARS")
    rag_chunk_overlap: int = Field(default=120, validation_alias="RAG_CHUNK_OVERLAP")

    audio_output_dir: Path = Field(
        default=Path("../data/tmp_audio"),
        validation_alias="AUDIO_OUTPUT_DIR",
    )

    whisper_model_size: str = Field(default="small", validation_alias="WHISPER_MODEL_SIZE")
    whisper_download_dir: Path = Field(
        default=Path("../data/whisper_models"),
        validation_alias="WHISPER_DOWNLOAD_DIR",
    )
    # Whisper auto-detect sometimes confuses Ukrainian/Russian on short/noisy audio.
    # Use "auto" for detection, or a fixed language code like "uk".
    whisper_language: str = Field(default="auto", validation_alias="WHISPER_LANGUAGE")

    piper_bin: str = Field(default="piper", validation_alias="PIPER_BIN")
    piper_voice_onnx: Path = Field(default=Path("../voices/voice.onnx"), validation_alias="PIPER_VOICE_ONNX")
    piper_voice_json: Path = Field(default=Path("../voices/voice.onnx.json"), validation_alias="PIPER_VOICE_JSON")
    piper_voice_onnx_en: Path = Field(
        default=Path("../voices/voice.onnx"),
        validation_alias="PIPER_VOICE_ONNX_EN",
    )
    piper_voice_json_en: Path = Field(
        default=Path("../voices/voice.onnx.json"),
        validation_alias="PIPER_VOICE_JSON_EN",
    )
    piper_voice_onnx_uk: Path = Field(
        default=Path("../voices/voice_uk.onnx"),
        validation_alias="PIPER_VOICE_ONNX_UK",
    )
    piper_voice_json_uk: Path = Field(
        default=Path("../voices/voice_uk.onnx.json"),
        validation_alias="PIPER_VOICE_JSON_UK",
    )

    def rag_index_path_for(self, language: str) -> Path:
        if language == "uk":
            return self.rag_index_path_uk
        return self.rag_index_path_en

    def rag_doc_glob_for(self, language: str) -> str:
        if language == "uk":
            return "*_uk.*"
        return "*_en.*"

    def piper_voice_onnx_for(self, language: str) -> Path:
        if language == "uk":
            return self.piper_voice_onnx_uk
        return self.piper_voice_onnx_en

    def piper_voice_json_for(self, language: str) -> Path:
        if language == "uk":
            return self.piper_voice_json_uk
        return self.piper_voice_json_en


def get_settings() -> Settings:
    return Settings()

