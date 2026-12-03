# CFA-bench

Network-forensics benchmark that drives an LLM agent over the pcaps in
`data/raw/eventID_*`.

## Installation

Requirements:

- `tshark` (`sudo apt-get install tshark`)
- [`uv`](https://docs.astral.sh/uv/) for Python environment/dependency management

Install the locked Python environment (Python 3.13 is selected from
`.python-version`; `uv` downloads it if needed):

```bash
uv sync
```

## Configuration

Create a `.env` file in the project root with your NVIDIA Build credentials:

```dotenv
NVIDIA_API_KEY=nvapi-...
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
# Optional model override (default: minimaxai/minimax-m3.1-flash)
NVIDIA_MODEL=minimaxai/minimax-m3.1-flash
# Optional, for models that expose reasoning effort (e.g. Nemotron)
NVIDIA_REASONING_EFFORT=

# Optional retry/backoff controls for LLM API rate limits (429) and 5xx errors
LLM_MAX_RETRIES=5          # retries after the first attempt
LLM_RETRY_MIN_WAIT=2       # seconds
LLM_RETRY_MAX_WAIT=60      # seconds
LLM_RETRY_MULTIPLIER=2

# Optional context limits (characters, ~4 chars/token)
# Per-observation cap and total scratchpad budget prevent context-length 400s
LLM_MAX_OBSERVATION_CHARS=20000
LLM_CONTEXT_CHARS=400000
```

The runner defaults to the `nvidia` provider and reads the key/base URL from
`.env`. OpenAI-compatible models served by NVIDIA Build use instructor-based
structured output through `ai4ensic.llm.LLMClient`.

## Running the benchmark

```bash
uv run python run_agent.py
```

Useful options:

```bash
# Short smoke run on the first task only
uv run python run_agent.py --limit 1 --max_iterations 8 --seed 99

# Pick another NVIDIA Build model
uv run python run_agent.py --LLM nvidia/nemotron-3.5-lightning-30b-a3b

# Use an OpenAI model instead (OPENAIKEY or OPENAI_API_KEY in .env)
uv run python run_agent.py --provider openai --LLM gpt-4o

# Retry only failed tasks from the existing results file (default behavior)
uv run python run_agent.py

# Ignore existing results and start from scratch
uv run python run_agent.py --no-resume
```

Results are written to `results/` and per-agent logs to `log/`.

By default a rerun **resumes**: tasks that already have a valid result are
skipped, while tasks that failed (e.g. a `429` error or `No answer`) are retried
and their old row is replaced. Use `--no-resume` to start from scratch.

Rate limits (`429`), server errors (`5xx`) and connection errors are retried
with exponential backoff; a `Retry-After` header from the API is honored up to
`LLM_RETRY_MAX_WAIT` seconds.
