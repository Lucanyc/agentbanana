#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ligengz/workspace/data/Heuristic_learning"
SWEBENCH_ROOT="${ROOT}/tools/SWE-bench"
PYTHON="${ROOT}/tools/.venv-swebench/bin/python"
PREDICTIONS="${ROOT}/agent-banana/runs/swebench_multimodal_vanilla/predictions_dev_harness.jsonl"
REPORT_DIR="${ROOT}/agent-banana/runs/swebench_multimodal_vanilla/local_docker_eval"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or not on PATH." >&2
  echo "Install Docker first, then rerun this script." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is not reachable by the current user." >&2
  echo "On Linux, add the user to the docker group and re-login/newgrp docker." >&2
  exit 1
fi

cd "${SWEBENCH_ROOT}"

"${PYTHON}" -m swebench.harness.run_evaluation \
  --dataset_name SWE-bench/SWE-bench_Multimodal \
  --split dev \
  --predictions_path "${PREDICTIONS}" \
  --max_workers "${MAX_WORKERS:-1}" \
  --run_id agent_banana_vanilla_gpt54_dev \
  --report_dir "${REPORT_DIR}" \
  --cache_level env \
  --clean True

