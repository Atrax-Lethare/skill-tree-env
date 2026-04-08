#!/usr/bin/env bash
# scripts/run_baseline.sh — run the LLM baseline (inference.py) against a live env.
#
# Required env vars:
#   SKILL_TREE_URL  e.g. http://localhost:7860 or https://your-space.hf.space
#   API_BASE_URL    e.g. https://router.huggingface.co/v1
#   MODEL_NAME      e.g. Qwen/Qwen2.5-72B-Instruct
#   HF_TOKEN        your HF / API token

set -euo pipefail
cd "$(dirname "$0")/.."

: "${SKILL_TREE_URL:?SKILL_TREE_URL must be set (e.g. http://localhost:7860)}"
: "${API_BASE_URL:=https://router.huggingface.co/v1}"
: "${MODEL_NAME:=Qwen/Qwen2.5-72B-Instruct}"
: "${HF_TOKEN:?HF_TOKEN must be set}"

export SKILL_TREE_URL API_BASE_URL MODEL_NAME HF_TOKEN

echo "==> Running LLM baseline"
echo "    SKILL_TREE_URL=$SKILL_TREE_URL"
echo "    API_BASE_URL=$API_BASE_URL"
echo "    MODEL_NAME=$MODEL_NAME"
python3 inference.py
