#!/usr/bin/env bash
# Compares llama.cpp CPU code variants on the same machine:
# NEON + i8mm (like android_armv8.6_1) vs SVE2 + i8mm (like android_armv9.0_1)
# vs NEON + dotprod, with the build options given as arguments.
#   tools/bench/run_variants.sh <config-name> [extra cmake args...]
set -uo pipefail

CFG="$1"; shift
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/bench-out"
MODELS="$ROOT/bench-models"
mkdir -p "$OUT" "$MODELS"
exec > >(tee -a "$OUT/$CFG.txt") 2>&1
echo "== config $CFG: $*"
lscpu | grep -E 'Model name|^CPU\(s\)'

LLAMA="$ROOT/android/app/src/main/cpp/llama.cpp"
if [ ! -d "$LLAMA" ]; then
  git clone -q --depth 1 --branch "$(cat "$ROOT/LLAMA_CPP_VERSION")" https://github.com/ggml-org/llama.cpp "$LLAMA"
  # Linux has no "i8mm without SVE" variant; add one that matches android_armv8.6_1.
  sed -i 's/^\(\s*\)ggml_add_cpu_backend_variant(armv8.6_1 /\1ggml_add_cpu_backend_variant(armv8.6_0    DOTPROD FP16_VECTOR_ARITHMETIC MATMUL_INT8)\n\1ggml_add_cpu_backend_variant(armv8.6_1 /' "$LLAMA/ggml/src/CMakeLists.txt"
  grep -n 'armv8.6_' "$LLAMA/ggml/src/CMakeLists.txt"
fi

BUILD="$ROOT/build-var-$CFG"
cmake -S "$ROOT/tools/bench" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release "$@" > "$OUT/$CFG-cmake.txt" 2>&1 || { tail -50 "$OUT/$CFG-cmake.txt"; exit 1; }
grep -i -E 'openmp|kleidi' "$OUT/$CFG-cmake.txt" | head -5
cmake --build "$BUILD" -j "$(nproc)" > "$OUT/$CFG-build.txt" 2>&1 || { tail -60 "$OUT/$CFG-build.txt"; exit 1; }
BIN="$BUILD/bench_bridge"
LIBDIR="$(dirname "$(find "$BUILD" -name 'libggml-cpu-*.so' | head -1)")"

fetch() {
  local repo="$1" re="$2" out="$3" name
  [ -s "$out" ] && return 0
  name=$(curl -fsSL "https://huggingface.co/api/models/$repo" | python3 -c '
import json, re, sys
files = [s["rfilename"] for s in json.load(sys.stdin).get("siblings", [])]
c = [f for f in files if re.search(sys.argv[1], f, re.I) and "mmproj" not in f.lower()]
print(c[0] if c else "")' "$re") || return 1
  [ -n "$name" ] && curl -fL --retry 3 -s -o "$out" "https://huggingface.co/$repo/resolve/main/$name"
}
fetch bartowski/google_gemma-4-E2B-it-GGUF 'Q4_K_M\.gguf$' "$MODELS/gemma4-e2b-q4_k_m.gguf"
fetch google/gemma-4-E2B-it-qat-q4_0-gguf '\.gguf$' "$MODELS/gemma4-e2b-qat-q4_0.gguf"

for m in "$MODELS"/*.gguf; do
  cat "$m" > /dev/null  # page cache, so load times are comparable
  for v in armv8.6_0 armv8.6_2 armv8.2_2; do
    [ -f "$LIBDIR/libggml-cpu-$v.so" ] || { echo "no $v"; continue; }
    D="$ROOT/var-$v"; rm -rf "$D"; mkdir -p "$D"; cp "$LIBDIR/libggml-cpu-$v.so" "$D/"
    echo; echo "######## $(basename "$m" .gguf) | $v | $CFG"
    for run in 1 2; do
      BACKEND_DIR="$D" timeout 900 "$BIN" "$m" 2 0 2>/dev/null | grep -E 'CPU :|threads 2:|first visible' | sed "s/^/  run$run /"
    done
  done
done
echo "== done $CFG"
