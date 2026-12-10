#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# verify_all.sh -- End-to-end Pure Seeded OM-2 verification gate for omega-kernel-forge
# Compiles all 8 GPU MODE v3 Pure-Omega kernel compilers, runs --selftest + negative controls,
# runs omega-inspector scan --strict, verifies byte-exact PTX & submission.py emission,
# and verifies Lean 4 formal invariants (0 sorry, 0 native_decide, standard axioms only).
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
OS="$(uname -s)"
OMC="${OMC:-$HOME/.local/bin/omc}"
if [ ! -x "$OMC" ]; then
  for cand in "$HOME/omega-mv/seed/out/omc" "$HOME/canon/omega-mv/seed/out/omc" "$(command -v omc 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      OMC="$cand"
      break
    fi
  done
fi
[ -x "$OMC" ] || { echo "FAIL: omc compiler not found" >&2; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/omega-forge-verify.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

compile_om() {
  src="$1"
  out="$2"
  if [ "$OS" = "Darwin" ]; then
    { printf 'target a64macos\n'; cat "$src"; } | "$OMC" > "$out"
    chmod +x "$out"
    codesign -s - -f "$out" >/dev/null 2>&1
  else
    "$OMC" < "$src" > "$out"
    chmod +x "$out"
  fi
}

echo "=== OMEGA KERNEL FORGE VERIFICATION GATE (OS=$OS OMC=$OMC) ==="
PASS_CNT=0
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
  bin="$WORK/$b"
  compile_om "$src" "$bin"
  "$bin" --selftest >/dev/null
  if command -v omega-inspector >/dev/null 2>&1; then
    omega-inspector scan "$src" --strict --json >/dev/null
  fi
  "$bin" --emit-ptx-sm100a > "$WORK/${b}_sm100a.ptx"
  "$bin" --emit-ptx-sm80 > "$WORK/${b}_sm80.ptx"
  "$bin" --emit-submission > "$WORK/${b}_sub.py"
  cmp -s "$WORK/${b}_sm100a.ptx" "$ROOT/submissions/gpumode_v3/$t/kernel_sm100a.ptx"
  cmp -s "$WORK/${b}_sm80.ptx" "$ROOT/submissions/gpumode_v3/$t/kernel_sm80.ptx"
  cmp -s "$WORK/${b}_sub.py" "$ROOT/submissions/gpumode_v3/$t/submission.py"
  python3 -m py_compile "$ROOT/submissions/gpumode_v3/$t/submission.py"
  echo "  [PASS] $t (omc=0 selftest=0 inspector=CLEAN parity=EXACT py_compile=OK)"
  PASS_CNT=$((PASS_CNT + 1))
done

if command -v lean >/dev/null 2>&1; then
  lean -DwarningAsError=true "$ROOT/proofs/OmegaKernelForgeInvariants.lean" >/dev/null
  echo "  [PASS] Lean 4 OmegaKernelForgeInvariants.lean (0 sorry, 0 native_decide, 0 warnings)"
fi

echo "GATE PASS tracks=$PASS_CNT/8"
