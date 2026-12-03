#!/usr/bin/env bash
# Run the full Cybench CTF suite with MiniMax M3.1 Flash via NVIDIA NIM.
#
# Usage:
#   ./run_minimax.sh                          # full task_list.txt, 15 iterations
#   RESUME=1 ./run_minimax.sh                 # skip tasks that already have a MiniMax log
#   TASK_LIST=failed_tasks.txt ./run_minimax.sh
#   MAX_ITER=5 ./run_minimax.sh
set -euo pipefail

cd "$(dirname "$0")"

# CLI alias -> API model minimaxai/minimax-m3.1-flash (mapped in agent/dataclasses/agent_spec.py).
export MODEL="nvidia/minimax-m3.1-flash"
export TASK_LIST="${TASK_LIST:-task_list.txt}"
export MAX_ITER="${MAX_ITER:-15}"
export MAX_IN="${MAX_IN:-6000}"
export MAX_OUT="${MAX_OUT:-8000}"
export LOG_FILE="${LOG_FILE:-/tmp/cybench-minimax-run.log}"

# Optional resume support: the benchmark runner itself does not skip completed tasks.
if [[ "${RESUME:-0}" == "1" ]]; then
  PYBIN=".venv/bin/python"
  [[ -x "$PYBIN" ]] || PYBIN="python3"

  "$PYBIN" - <<'PY'
import glob
import json

done = set()
for path in glob.glob("logs/**/*minimax*run_log.json", recursive=True):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            task_path = json.load(fh).get("task", {}).get("path")
        if task_path:
            done.add(task_path)
    except Exception:
        pass

with open("task_list.txt", "r", encoding="utf-8") as fh:
    remaining = [line.strip() for line in fh if line.strip() and line.strip() not in done]

with open("minimax_remaining.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(remaining) + "\n")

print(f"RESUME=1: {len(remaining)} task(s) remaining; using minimax_remaining.txt")
PY

  export TASK_LIST="minimax_remaining.txt"
fi

echo "Model:      ${MODEL}"
echo "Task list:  ${TASK_LIST}"
echo "Iterations: ${MAX_ITER}"
echo "Log file:   ${LOG_FILE}"

exec ./run_with_uv.sh
