#!/usr/bin/env bash
# Downloads the speech models and puts them into the APK assets
# (android/app/src/main/assets/models).
#
#   scripts/prepare_models.sh [voice]     voice: irina (default), dmitri, denis, ruslan
set -euo pipefail

VOICE="${1:-irina}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="${MODEL_CACHE:-$ROOT/.model-cache}"
OUT="$ROOT/android/app/src/main/assets/models"
BASE="https://github.com/k2-fsa/sherpa-onnx/releases/download"

ASR="sherpa-onnx-nemo-ctc-punct-giga-am-v3-russian-2025-12-16"
TTS="vits-piper-ru_RU-${VOICE}-medium"

mkdir -p "$CACHE"

fetch() {
  local url="$1" name="$2"
  if [ ! -s "$CACHE/$name" ]; then
    echo "Downloading $name"
    curl -fL --retry 5 --retry-delay 5 -o "$CACHE/$name.part" "$url"
    mv "$CACHE/$name.part" "$CACHE/$name"
  fi
}

fetch "$BASE/asr-models/$ASR.tar.bz2" "$ASR.tar.bz2"
fetch "$BASE/asr-models/silero_vad.onnx" "silero_vad.onnx"
fetch "$BASE/tts-models/$TTS.tar.bz2" "$TTS.tar.bz2"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

rm -rf "$OUT"
mkdir -p "$OUT/asr" "$OUT/vad" "$OUT/tts"

tar xjf "$CACHE/$ASR.tar.bz2" -C "$TMP"
cp "$TMP/$ASR/model.int8.onnx" "$TMP/$ASR/tokens.txt" "$OUT/asr/"
cp "$TMP/$ASR/LICENSE" "$OUT/asr/LICENSE.txt"

cp "$CACHE/silero_vad.onnx" "$OUT/vad/"

tar xjf "$CACHE/$TTS.tar.bz2" -C "$TMP"
cp "$TMP/$TTS/ru_RU-${VOICE}-medium.onnx" "$OUT/tts/voice.onnx"
cp "$TMP/$TTS/tokens.txt" "$OUT/tts/"
cp "$TMP/$TTS/MODEL_CARD" "$OUT/tts/MODEL_CARD.txt"
cp -r "$TMP/$TTS/espeak-ng-data" "$OUT/tts/"
# Only Russian and English pronunciation dictionaries are needed; voice variants are unused.
find "$OUT/tts/espeak-ng-data" -maxdepth 1 -name '*_dict' ! -name ru_dict ! -name en_dict -delete
rm -rf "$OUT/tts/espeak-ng-data/voices/!v"

python3 - "$OUT" "$ASR+$TTS+1" <<'EOF'
import json, os, sys
out, version = sys.argv[1], sys.argv[2]
files = []
for root, _, names in os.walk(out):
    for n in sorted(names):
        p = os.path.join(root, n)
        rel = os.path.relpath(p, out)
        if rel == "manifest.json":
            continue
        files.append({"path": rel, "size": os.path.getsize(p)})
files.sort(key=lambda f: f["path"])
with open(os.path.join(out, "manifest.json"), "w") as f:
    json.dump({"version": version, "files": files}, f, ensure_ascii=False, indent=1)
print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e6:.1f} MB, version {version}")
EOF
