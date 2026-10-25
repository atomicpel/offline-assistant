#!/usr/bin/env bash
# CI benchmark: builds the native bridge for the host (ARM64 Linux), downloads
# the Gemma 4 E2B models and measures speed. Results go to $OUT.
#   tools/bench/run_bench.sh <config-name> [extra cmake args...]
set -uo pipefail

CFG="$1"; shift
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/bench-out"
MODELS="$ROOT/bench-models"
mkdir -p "$OUT" "$MODELS"
LOG="$OUT/$CFG.txt"
exec > >(tee -a "$LOG") 2>&1

echo "== config $CFG: $*"
uname -a
lscpu | grep -E 'Model name|^CPU\(s\)|Flags' | cut -c1-300
free -m

if [ ! -d "$ROOT/android/app/src/main/cpp/llama.cpp" ]; then
  git clone -q --depth 1 --branch "$(cat "$ROOT/LLAMA_CPP_VERSION")" https://github.com/ggml-org/llama.cpp "$ROOT/android/app/src/main/cpp/llama.cpp"
fi

BUILD="$ROOT/build-bench-$CFG"
cmake -S "$ROOT/tools/bench" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release "$@" > "$OUT/$CFG-cmake.txt" 2>&1 || { tail -50 "$OUT/$CFG-cmake.txt"; exit 1; }
SECONDS=0
cmake --build "$BUILD" -j "$(nproc)" > "$OUT/$CFG-build.txt" 2>&1 || { tail -80 "$OUT/$CFG-build.txt"; exit 1; }
echo "build ${SECONDS}s"
BIN="$BUILD/bench_bridge"
LIBDIR="$(dirname "$(find "$BUILD" -name 'libggml-cpu-*.so' | head -1)")"
ls "$LIBDIR" | grep ggml-cpu

fetch() {  # repo regex out
  local repo="$1" re="$2" out="$3" name
  [ -s "$out" ] && return 0
  name=$(curl -fsSL "https://huggingface.co/api/models/$repo" | python3 -c '
import json, re, sys
files = [s["rfilename"] for s in json.load(sys.stdin).get("siblings", [])]
c = [f for f in files if re.search(sys.argv[1], f, re.I) and "mmproj" not in f.lower()]
print(c[0] if c else "")' "$re") || return 1
  [ -n "$name" ] || return 1
  echo "download $repo/$name"
  curl -fL --retry 3 -s -o "$out" "https://huggingface.co/$repo/resolve/main/$name" && ls -la "$out"
}

fetch bartowski/google_gemma-4-E2B-it-GGUF 'Q4_K_M\.gguf$' "$MODELS/gemma4-e2b-q4_k_m.gguf" \
  || fetch unsloth/gemma-4-E2B-it-GGUF 'Q4_K_M\.gguf$' "$MODELS/gemma4-e2b-q4_k_m.gguf" \
  || echo "Q4_K_M model not found"
fetch google/gemma-4-E2B-it-qat-q4_0-gguf '\.gguf$' "$MODELS/gemma4-e2b-qat-q4_0.gguf" || echo "QAT Q4_0 model not found"

if [ "$CFG" = a ]; then
  pip install -q gguf > /dev/null 2>&1 && for m in "$MODELS"/*.gguf; do
    python3 - "$m" <<'EOF' > "$OUT/tensors-$(basename "$m" .gguf).txt" 2>&1
import sys
from collections import defaultdict
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
by_type = defaultdict(lambda: [0, 0])
rows = []
for t in r.tensors:
    by_type[t.tensor_type.name][0] += 1
    by_type[t.tensor_type.name][1] += int(t.n_bytes)
    rows.append((int(t.n_bytes), t.name, t.tensor_type.name, list(map(int, t.shape))))
print("type      count   MB")
for k, (n, b) in sorted(by_type.items(), key=lambda x: -x[1][1]):
    print(f"{k:8s} {n:6d} {b/1e6:9.1f}")
print("\nlargest tensors:")
for b, n, ty, sh in sorted(rows, reverse=True)[:25]:
    print(f"{b/1e6:9.1f} MB  {ty:6s} {n} {sh}")
EOF
  done
fi

for m in "$MODELS"/*.gguf; do
  [ -s "$m" ] || continue
  echo
  echo "######## $(basename "$m") (config $CFG)"
  BACKEND_DIR="$LIBDIR" timeout 1800 "$BIN" "$m" 1,2,3,4 1
  if [ "$CFG" = a ]; then
    # same build, but force the variant without SVE (NEON + dotprod) to see if SVE code paths are slower
    NOSVE="$ROOT/nosve-libs"; rm -rf "$NOSVE"; mkdir -p "$NOSVE"
    cp "$LIBDIR"/libggml-cpu-armv8.2_2.so "$NOSVE"/ 2>/dev/null
    if ls "$NOSVE"/*.so > /dev/null 2>&1; then
      echo; echo "######## $(basename "$m") forced variant armv8.2_2 (no SVE, no i8mm)"
      BACKEND_DIR="$NOSVE" timeout 1800 "$BIN" "$m" 4 0 | grep -E 'devices|CPU :|threads|first visible|answer|load'
    fi
  fi
done
echo "== done $CFG"
