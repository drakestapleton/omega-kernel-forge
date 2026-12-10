#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# build_x86linux_kit.sh -- Cross-compile static x86_64 Linux Pure-OM-2 binaries
# for Zero-Trust deployment to ephemeral rented B200 (sm_100a) hosts.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
OMC="${OMC:-$HOME/.local/bin/omc}"
OUT="$ROOT/build/x86linux"
mkdir -p "$OUT"

[ -x "$OMC" ] || { echo "FAIL: omc compiler not found at $OMC" >&2; exit 1; }

echo "=== BUILDING ZERO-TRUST STATIC x86linux KIT (OMC=$OMC) ==="
for pair in \
  "conv2d_v3:omega_conv2d" \
  "grayscale_v3:omega_grayscale" \
  "histogram_v3:omega_histogram" \
  "matmul_v3:omega_matmul" \
  "prefixsum_v3:omega_prefixsum" \
  "sort_v3:omega_sort" \
  "vectoradd_v3:omega_vectoradd" \
  "vectorsum_v3:omega_vectorsum"; do
  t="${pair%%:*}"
  b="${pair##*:}"
  src="$ROOT/src/tracks/$t/${b}.om"
  { printf 'target x86linux\n'; cat "$src"; } | "$OMC" > "$OUT/$b"
  chmod +x "$OUT/$b"
  file -b "$OUT/$b" | grep -q "ELF 64-bit LSB executable, x86-64" || { echo "FAIL: $b not x86-64 ELF" >&2; exit 1; }
  echo "  [OK] $b ($(wc -c < "$OUT/$b" | tr -d ' ') B)"
done

{ printf 'target x86linux\n'; cat "$ROOT/src/autotune_sm100a_b200.om"; } | "$OMC" > "$OUT/autotune_sm100a_b200"
chmod +x "$OUT/autotune_sm100a_b200"
file -b "$OUT/autotune_sm100a_b200" | grep -q "ELF 64-bit LSB executable, x86-64" || { echo "FAIL: autotune_sm100a_b200 not x86-64 ELF" >&2; exit 1; }
echo "  [OK] autotune_sm100a_b200 ($(wc -c < "$OUT/autotune_sm100a_b200" | tr -d ' ') B)"

# Emit zero-trust runner and schedule plan using native macOS/host binary
TMPBIN="$ROOT/build/autotune_sm100a_b200_host"
if [ "$(uname -s)" = "Darwin" ]; then
  { printf 'target a64macos\n'; cat "$ROOT/src/autotune_sm100a_b200.om"; } | "$OMC" > "$TMPBIN"
  chmod +x "$TMPBIN"
  codesign -s - -f "$TMPBIN" >/dev/null 2>&1
else
  "$OMC" < "$ROOT/src/autotune_sm100a_b200.om" > "$TMPBIN"
  chmod +x "$TMPBIN"
fi
"$TMPBIN" --selftest
"$TMPBIN" --plan > "$OUT/schedule_plan.tsv"
"$TMPBIN" --emit-harness > "$OUT/autotune_b200_runner.py"
chmod +x "$OUT/autotune_b200_runner.py"
python3 -m py_compile "$OUT/autotune_b200_runner.py"
rm -rf "$OUT/__pycache__"

(cd "$OUT" && find . -maxdepth 1 -type f ! -name 'MANIFEST_SHA256.txt' | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256) > "$OUT/MANIFEST_SHA256.txt"
echo "X86LINUX_KIT_PASS count=$(wc -l < "$OUT/MANIFEST_SHA256.txt" | tr -d ' ') dir=$OUT"
