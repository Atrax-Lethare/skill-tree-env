#!/usr/bin/env bash
# scripts/smoke_test.sh — local end-to-end smoke test before pushing to HF Spaces.
#
# 1. Builds the Docker image
# 2. Runs the container
# 3. Pings /health and /reset
# 4. Runs the in-process heuristic baseline (no LLM, no torch needed)
# 5. Cleans up

set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="skill-tree-env:smoke"
NAME="skill-tree-env-smoke"
PORT="${PORT:-7861}"

echo "==> Building Docker image ($IMAGE) ..."
docker build -t "$IMAGE" .

echo "==> Stopping any previous container ..."
docker rm -f "$NAME" 2>/dev/null || true

echo "==> Starting container on port $PORT ..."
docker run -d --rm --name "$NAME" -p "$PORT:7860" -e PORT=7860 "$IMAGE"

cleanup() { docker stop "$NAME" 2>/dev/null || true; }
trap cleanup EXIT

echo "==> Waiting for /health ..."
for i in $(seq 1 30); do
  if curl -sf "http://localhost:$PORT/health" >/dev/null; then
    echo "    ready after ${i}s"
    break
  fi
  sleep 1
done

echo "==> POST /reset ..."
curl -sf -X POST -H "Content-Type: application/json" -d '{"task_name":"linear_chain"}' \
  "http://localhost:$PORT/reset" | python3 -m json.tool | head -20

echo "==> GET /tasks ..."
curl -sf "http://localhost:$PORT/tasks" | python3 -m json.tool

echo "==> Running in-process baseline runner ..."
python3 -m agents.run_all_baselines

echo
echo "==> Smoke test PASSED."
