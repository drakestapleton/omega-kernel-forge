#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# submit_gpumode_b200.sh -- Submit all 8 Pure-Omega Blackwell kernels to GPU MODE v3 (B200) via popcorn-cli
# Usage:
#   1) One-time OAuth registration: popcorn-cli register github
#   2) Dry-run test mode:           sh scripts/submit_gpumode_b200.sh test
#   3) Live leaderboard submit:     sh scripts/submit_gpumode_b200.sh leaderboard
set -eu

MODE="${1:-test}"
GPU="${2:-B200}"
ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
POPCORN="${POPCORN:-$HOME/.local/bin/popcorn-cli}"
[ -x "$POPCORN" ] || POPCORN="$(command -v popcorn-cli)"

echo "=== OMEGA KERNEL FORGE -> GPU MODE v3 SUBMISSION (MODE=$MODE GPU=$GPU) ==="
for track in conv2d_v3 sort_v3 histogram_v3 prefixsum_v3 matmul_v3 vectorsum_v3 vectoradd_v3 grayscale_v3; do
  sub="$ROOT/submissions/gpumode_v3/$track/submission.py"
  echo "--- Submitting $track ($sub) ---"
  "$POPCORN" submit --no-tui --gpu "$GPU" --leaderboard "$track" --mode "$MODE" "$sub"
done
