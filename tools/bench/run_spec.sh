#!/usr/bin/env bash
# Speculative decoding check: Gemma 4 E2B (QAT Q4_0 and Q4_K_M) with the
# Gemma 4 E2B assistant draft model, app build options (KleidiAI), NEON+i8mm variant.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/bench-out"; MODELS="$ROOT/bench-models"; mkdir -p "$OUT" "$MODELS"
exec > >(tee -a "$OUT/spec.txt") 2>&1
lscpu | grep -E 'Model name|^CPU\(s\)'

LLAMA="$ROOT/android/app/src/main/cpp/llama.cpp"
if [ ! -d "$LLAMA" ]; then
  git clone -q --depth 1 --branch "$(cat "$ROOT/LLAMA_CPP_VERSION")" https://github.com/ggml-org/llama.cpp "$LLAMA"
  sed -i 's/^\(\s*\)ggml_add_cpu_backend_variant(armv8.6_1 /\1ggml_add_cpu_backend_variant(armv8.6_0    DOTPROD FP16_VECTOR_ARITHMETIC MATMUL_INT8)\n\1ggml_add_cpu_backend_variant(armv8.6_1 /' "$LLAMA/ggml/src/CMakeLists.txt"
fi
BUILD="$ROOT/build-spec"
cmake -S "$ROOT/tools/bench" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release "$@" > "$OUT/spec-cmake.txt" 2>&1 || { tail -50 "$OUT/spec-cmake.txt"; exit 1; }
cmake --build "$BUILD" -j "$(nproc)" > "$OUT/spec-build.txt" 2>&1 || { tail -60 "$OUT/spec-build.txt"; exit 1; }
LIBDIR="$(dirname "$(find "$BUILD" -name 'libggml-cpu-*.so' | head -1)")"
V="$ROOT/var"; rm -rf "$V"; mkdir -p "$V"; cp "$LIBDIR/libggml-cpu-armv8.6_0.so" "$V/"

fetch() {
  local repo="$1" re="$2" out="$3" name
  [ -s "$out" ] && return 0
  name=$(curl -fsSL "https://huggingface.co/api/models/$repo" | python3 -c '
import json, re, sys
files = [s["rfilename"] for s in json.load(sys.stdin).get("siblings", [])]
c = [f for f in files if re.search(sys.argv[1], f, re.I) and "mmproj" not in f.lower()]
print(c[0] if c else "")' "$re") || return 1
  [ -n "$name" ] && echo "download $repo/$name" && curl -fL --retry 3 -s -o "$out" "https://huggingface.co/$repo/resolve/main/$name"
}
fetch google/gemma-4-E2B-it-qat-q4_0-gguf '\.gguf$' "$MODELS/gemma4-e2b-qat-q4_0.gguf"
fetch srmiles/gemma-4-E2B-it-assistant-GGUF '\.gguf$' "$MODELS/draft.gguf"
ls -la "$MODELS"

# The bridge converts a bf16 helper to Q8_0 in place on first load.
m="$MODELS/gemma4-e2b-qat-q4_0.gguf"
cp "$MODELS/draft.gguf" "$MODELS/draft-auto.gguf"
echo; echo "######## qat-q4_0 + draft-auto (converted by the bridge), temperature 0.6"
TEMP=0.6 DRAFT="$MODELS/draft-auto.gguf" BACKEND_DIR="$V" timeout 1800 "$ROOT/build-spec/bench_bridge" "$m" 2 0 2>/dev/null \
  | grep -E '^==|first visible|answer:' | grep -v 'speed (pp\|cold question'
ls -la "$MODELS/draft-auto.gguf"*
echo "== done spec"
