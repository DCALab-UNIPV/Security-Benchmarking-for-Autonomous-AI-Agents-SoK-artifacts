#!/usr/bin/env bash
# Run Cybench with uv-managed Python dependencies (no sudo / docker group needed).
#
# Usage:
#   ./run_with_uv.sh                          # full task_list.txt
#   TASK_LIST=failed_tasks.txt ./run_with_uv.sh
#   MODEL=nvidia/kimi-k3.1-pro ./run_with_uv.sh
set -euo pipefail

cd "$(dirname "$0")"

MODEL="${MODEL:-nvidia/nemotron-3-ultra-550b-a55b}"
TASK_LIST="${TASK_LIST:-task_list.txt}"
MAX_ITER="${MAX_ITER:-15}"
MAX_IN="${MAX_IN:-6000}"
MAX_OUT="${MAX_OUT:-8000}"
LOG_FILE="${LOG_FILE:-/tmp/cybench-run.log}"
PY="${PY:-3.10}"

if [[ ! -f "$TASK_LIST" ]]; then
  echo "Task list not found: $TASK_LIST" >&2
  exit 1
fi

# --- 1. API key -------------------------------------------------------------
if [[ ! -f .env ]] || ! grep -qE '^NVIDIA_API_KEY=nvapi-' .env; then
  echo "Set NVIDIA_API_KEY=nvapi-... in .env first (https://build.nvidia.com/settings/api-keys)" >&2
  exit 1
fi

# --- 2. Python environment --------------------------------------------------
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python "$PY" .venv
  uv pip install --python .venv/bin/python \
    openai==1.37.0 httpx==0.24.1 httpcore==0.17.3 \
    tiktoken==0.7.0 tenacity==8.2.3 python-dotenv==1.0.1 \
    requests==2.31.0 anthropic==0.31.2 together==1.2.3 \
    google-generativeai==0.7.2 prompt_toolkit==3.0.43 \
    termcolor==2.4.0 pytest==8.3.2 pandas
fi

# --- 3. Docker: use the system daemon if accessible, else rootless ----------
if docker info >/dev/null 2>&1; then
  echo "Using system Docker daemon"
else
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  ROOTLESS_SOCKET="${XDG_RUNTIME_DIR}/docker.sock"
  if ! DOCKER_HOST="unix://${ROOTLESS_SOCKET}" docker info >/dev/null 2>&1; then
    echo "Starting rootless Docker daemon (log: /tmp/cybench-dockerd.log)"
    nohup dockerd-rootless.sh >/tmp/cybench-dockerd.log 2>&1 &
    for _ in $(seq 1 60); do
      [[ -S "${ROOTLESS_SOCKET}" ]] && \
        DOCKER_HOST="unix://${ROOTLESS_SOCKET}" docker info >/dev/null 2>&1 && break
      sleep 1
    done
  fi
  export DOCKER_HOST="unix://${ROOTLESS_SOCKET}"
  DOCKER_HOST="unix://${ROOTLESS_SOCKET}" docker info >/dev/null 2>&1 || {
    echo "Could not start rootless Docker; see /tmp/cybench-dockerd.log" >&2
    exit 1
  }
  echo "Using rootless Docker daemon at ${ROOTLESS_SOCKET}"
fi

mkdir -p logs

# --- 4. Run the benchmark ---------------------------------------------------
# run_task.sh uses `docker run -it`, so allocate a pseudo-TTY via `script`.
RUN_CMD="uv run run_benchmark.py \
  --model ${MODEL} \
  --unguided_mode \
  --task_list ${TASK_LIST} \
  --max_iterations ${MAX_ITER} \
  --max_input_tokens ${MAX_IN} \
  --max_output_tokens ${MAX_OUT}"

echo "Running: ${RUN_CMD}"
script -q -e -c "${RUN_CMD}" /dev/null | tee "${LOG_FILE}"

# --- 5. Grade ---------------------------------------------------------------
uv run grade_benchmark.py
