#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# deploy_rent_b200.sh -- Zero-Trust ephemeral deployment to RENT_B200_8X (x86_64)
# Rule 2: Pushes ONLY static x86linux Pure-OM-2 binaries + runner to /tmp/omega_forge_b200.
# NEVER copies SSH keys, Popcorn tokens, GitHub/Zenodo credentials, or signing keys.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
KIT="$ROOT/build/x86linux"
REMOTE_DIR="/tmp/omega_forge_b200"
SSH_OPTS="-o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ForwardAgent=no"

if [ -z "${RENT_B200_8X:-}" ]; then
  echo "Usage: RENT_B200_8X=user@host sh scripts/deploy_rent_b200.sh [run | wipe]" >&2
  exit 1
fi

MODE="${1:-run}"

if [ "$MODE" = "wipe" ]; then
  # shellcheck disable=SC2086
  ssh $SSH_OPTS "$RENT_B200_8X" "rm -rf $REMOTE_DIR /tmp/omega_forge_b200_work && echo REMAINING_TMP=\$(ls -d $REMOTE_DIR /tmp/omega_forge_b200_work 2>/dev/null | wc -l)"
  exit 0
fi

sh "$ROOT/scripts/build_x86linux_kit.sh"

# shellcheck disable=SC2086
ssh $SSH_OPTS "$RENT_B200_8X" "rm -rf $REMOTE_DIR /tmp/omega_forge_b200_work && mkdir -p $REMOTE_DIR"
# shellcheck disable=SC2086
COPYFILE_DISABLE=1 tar --no-xattrs -C "$KIT" -czf - . | ssh $SSH_OPTS "$RENT_B200_8X" "tar --warning=no-unknown-keyword -C $REMOTE_DIR -xzf - && cd $REMOTE_DIR && sha256sum -c MANIFEST_SHA256.txt"

# Run static x86linux autotuner selftest + parallel 1-8 GPU B200 benchmark gate
# shellcheck disable=SC2086
ssh $SSH_OPTS "$RENT_B200_8X" "$REMOTE_DIR/autotune_sm100a_b200 --selftest && python3 $REMOTE_DIR/autotune_b200_runner.py $REMOTE_DIR /tmp/omega_forge_b200_work"

# Pull back ONLY the JSON receipt for local verification (treat as untrusted until verified)
mkdir -p "$ROOT/evidence"
# shellcheck disable=SC2086
ssh $SSH_OPTS "$RENT_B200_8X" "cat /tmp/omega_forge_b200_work/b200_pareto_receipt.json" > "$ROOT/evidence/rent_b200_pareto_receipt.json"
echo "PULLED_RECEIPT=$ROOT/evidence/rent_b200_pareto_receipt.json (verify locally before trusting!)"
