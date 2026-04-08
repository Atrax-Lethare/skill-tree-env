#!/usr/bin/env bash
# scripts/train_dqn.sh — train the PyTorch DQN tutor.
#
# Requires: pip install -r requirements-agent.txt
# Runtime: ~5 minutes on a modern CPU.

set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${1:-branching_tree}"
STEPS="${2:-50000}"
OUT="agents/dqn/checkpoints/dqn_${TASK}.pt"

echo "==> Training DQN on task=$TASK for $STEPS steps → $OUT"
python3 -m agents.dqn.train --task "$TASK" --steps "$STEPS" --out "$OUT"
echo "==> Done. Checkpoint saved to $OUT"
