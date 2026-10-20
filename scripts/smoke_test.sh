#!/usr/bin/env bash
# Installs the APK on a running emulator and runs the app's self-test
# (speech synthesis -> recognition round trip, model load, spoken answer).
#
#   scripts/smoke_test.sh app.apk tiny-model.gguf [out_dir]
set -uo pipefail

APK="$1"
MODEL="$2"
OUT="${3:-smoke}"
PKG=ru.atomicpel.offline_assistant
mkdir -p "$OUT"

adb wait-for-device
adb shell getprop ro.product.cpu.abilist > "$OUT/device.txt"
adb shell getprop ro.build.version.release >> "$OUT/device.txt"
cat "$OUT/device.txt"

echo "Installing $(du -h "$APK" | cut -f1) APK"
adb install -r -g "$APK" 2>&1 | tee "$OUT/install.txt"
grep -q Success "$OUT/install.txt" || { echo "install failed"; exit 1; }

DIR="/sdcard/Android/data/$PKG/files"
adb shell mkdir -p "$DIR"
adb push "$MODEL" "$DIR/tiny.gguf"

adb logcat -c
# adb shell joins arguments into one command line: quote values for the device shell.
adb shell am start -W -n "$PKG/.MainActivity" -a android.intent.action.MAIN \
  --es smoke_model "'file://$DIR/tiny.gguf'" \
  --es smoke_question "'Once upon a time'" | tee "$OUT/start.txt"

status=timeout
for i in $(seq 1 120); do
  sleep 5
  adb logcat -d -v time > "$OUT/logcat.txt"
  grep -E 'I/flutter' "$OUT/logcat.txt" > "$OUT/app-log.txt"
  if grep -q 'SMOKE: done' "$OUT/app-log.txt"; then status=done; break; fi
  if grep -qE 'FATAL EXCEPTION|Fatal signal|Process .*'"$PKG"'.* has died|ANR in '"$PKG" "$OUT/logcat.txt"; then
    status=crash
    break
  fi
  if [ $((i % 6)) -eq 0 ]; then echo "waiting... $((i * 5)) s"; tail -n 3 "$OUT/app-log.txt"; fi
done

sleep 2
adb exec-out screencap -p > "$OUT/screen.png" || true
adb logcat -d -v time > "$OUT/logcat.txt"
grep -E 'I/flutter' "$OUT/logcat.txt" > "$OUT/app-log.txt"
grep -E 'llm_bridge|sherpa|AudioCapture|PcmPlayer|AndroidRuntime|DEBUG  |libc  ' "$OUT/logcat.txt" | tail -n 200 > "$OUT/native-log.txt"

echo "===== status: $status"
grep 'SMOKE:' "$OUT/app-log.txt" | sed 's/^.*SMOKE:/SMOKE:/'

[ "$status" = done ] || exit 1
grep -q 'SMOKE: error' "$OUT/app-log.txt" && exit 1
grep -q 'SMOKE: answer' "$OUT/app-log.txt" || exit 1
exit 0
