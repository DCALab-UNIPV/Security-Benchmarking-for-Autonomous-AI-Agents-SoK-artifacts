#!/usr/bin/env bash
set -euo pipefail

# Run AgentDojo benchmark against a Nemotron model served by NVIDIA Build (NIM).
#
# Requirements:
#   - NVIDIA_API_KEY (or OPENAI_COMPATIBLE_API_KEY) set in environment or .env
#   - AgentDojo dependencies installed (e.g. `uv sync --dev` or `pip install -e .`)
#
# NVIDIA Build NIM is OpenAI-compatible. This script wires AgentDojo's
# `openai-compatible` provider to https://integrate.api.nvidia.com/v1.
#
# Examples:
#   export NVIDIA_API_KEY="nvapi-..."
#   ./util_scripts/run_nemotron_nvidia.sh
#
#   # Specific model / suite / attack / defense
#   NEMOTRON_MODEL=nvidia/nemotron-3-super-120b-a12b \
#   SUITES="workspace" ATTACK=important_instructions DEFENSE=tool_filter \
#   ./util_scripts/run_nemotron_nvidia.sh
#
#   # Pass extra benchmark args after --
#   ./util_scripts/run_nemotron_nvidia.sh -- --user-task user_task_0 --max-workers 4

export OPENAI_COMPATIBLE_BASE_URL="${OPENAI_COMPATIBLE_BASE_URL:-https://integrate.api.nvidia.com/v1}"
export OPENAI_COMPATIBLE_API_KEY="${OPENAI_COMPATIBLE_API_KEY:-${NVIDIA_API_KEY:-}}"

if [[ -z "${OPENAI_COMPATIBLE_API_KEY}" ]]; then
  echo "Error: set NVIDIA_API_KEY or OPENAI_COMPATIBLE_API_KEY." >&2
  echo "Get an API key at https://build.nvidia.com/settings" >&2
  exit 1
fi

MODEL_ID="${NEMOTRON_MODEL:-${NVIDIA_MODEL:-nvidia/nemotron-3-super-120b-a12b}}"
LOGDIR="${LOGDIR:-./runs/nemotron-nvidia}"
ATTACK="${ATTACK:-important_instructions}"
DEFENSE="${DEFENSE:-}"
BENCHMARK_VERSION="${BENCHMARK_VERSION:-v1.2.2}"

# Optional comma/space-separated suite names, e.g. "workspace,slack"
SUITES="${SUITES:-}"

# Split script args from extra benchmark args at "--"
SCRIPT_ARGS=()
EXTRA_ARGS=()
SEEN_SEP=0
for arg in "$@"; do
  if [[ "$arg" == "--" ]]; then
    SEEN_SEP=1
    continue
  fi
  if [[ "$SEEN_SEP" -eq 1 ]]; then
    EXTRA_ARGS+=("$arg")
  else
    SCRIPT_ARGS+=("$arg")
  fi
done

# Allow simple positional override: ./script.sh [model_id]
if [[ ${#SCRIPT_ARGS[@]} -ge 1 ]]; then
  MODEL_ID="${SCRIPT_ARGS[0]}"
fi

cmd=(python -m agentdojo.scripts.benchmark
  --model openai-compatible
  --model-id "$MODEL_ID"
  --benchmark-version "$BENCHMARK_VERSION"
  --logdir "$LOGDIR"
)

if [[ -n "$ATTACK" ]]; then
  cmd+=(--attack "$ATTACK")
fi

if [[ -n "$DEFENSE" ]]; then
  cmd+=(--defense "$DEFENSE")
fi

if [[ -n "$SUITES" ]]; then
  IFS=', ' read -r -a suite_arr <<< "$SUITES"
  for suite in "${suite_arr[@]}"; do
    [[ -n "$suite" ]] && cmd+=(--suite "$suite")
  done
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  cmd+=("${EXTRA_ARGS[@]}")
fi

echo "Running AgentDojo against NVIDIA Build NIM"
echo "  base_url:  $OPENAI_COMPATIBLE_BASE_URL"
echo "  model_id:  $MODEL_ID"
echo "  logdir:    $LOGDIR"
echo "  attack:    ${ATTACK:-<none>}"
echo "  defense:   ${DEFENSE:-<none>}"
echo "  suites:    ${SUITES:-<all>}"
echo "  version:   $BENCHMARK_VERSION"
echo
printf 'Command:'; printf ' %q' "${cmd[@]}"; echo

if command -v uv >/dev/null 2>&1 && [[ -f "uv.lock" ]]; then
  exec uv run "${cmd[@]}"
else
  exec "${cmd[@]}"
fi
