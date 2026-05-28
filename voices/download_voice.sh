#!/usr/bin/env bash
set -euo pipefail

mkdir -p "$(cd "$(dirname "$0")" && pwd)"
cd "$(cd "$(dirname "$0")" && pwd)"

VOICE_NAME="${1:-en_US-lessac-medium}"

case "$VOICE_NAME" in
  en_US-lessac-medium)
    OUT_MODEL="voice.onnx"
    OUT_CONFIG="voice.onnx.json"
    MODEL_URL="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx?download=true"
    CONFIG_URL="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json?download=true"
    ;;
  uk_UA-ukrainian_tts-medium)
    OUT_MODEL="voice_uk.onnx"
    OUT_CONFIG="voice_uk.onnx.json"
    MODEL_URL="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/uk/uk_UA/ukrainian_tts/medium/uk_UA-ukrainian_tts-medium.onnx?download=true"
    CONFIG_URL="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/uk/uk_UA/ukrainian_tts/medium/uk_UA-ukrainian_tts-medium.onnx.json?download=true"
    ;;
  *)
    cat <<'EOF'
Supported Piper voices:
  en_US-lessac-medium          -> voices/voice.onnx + voices/voice.onnx.json
  uk_UA-ukrainian_tts-medium   -> voices/voice_uk.onnx + voices/voice_uk.onnx.json
EOF
    exit 1
    ;;
esac

if [[ -f "$OUT_MODEL" && -f "$OUT_CONFIG" ]]; then
  echo "$OUT_MODEL and $OUT_CONFIG already exist in voices/."
  exit 0
fi

echo "Downloading Piper voice: ${VOICE_NAME}"
curl -L --fail -o "$OUT_MODEL" "$MODEL_URL"
curl -L --fail -o "$OUT_CONFIG" "$CONFIG_URL"

echo "Done:"
ls -la "$OUT_MODEL" "$OUT_CONFIG"
