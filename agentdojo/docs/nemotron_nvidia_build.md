# Running AgentDojo with Nemotron on NVIDIA Build (NIM)

AgentDojo already supports OpenAI-compatible endpoints through the `openai-compatible` model/provider. NVIDIA Build exposes Nemotron models through an OpenAI-compatible API at `https://integrate.api.nvidia.com/v1`, so no AgentDojo source changes are required.

## Prerequisites

- An NVIDIA API key from https://build.nvidia.com/settings
- AgentDojo dependencies installed in this repo:

```bash
uv sync --dev
# or: pip install -e .
```

## Configure environment

```bash
export NVIDIA_API_KEY="nvapi-..."   # required
export OPENAI_COMPATIBLE_BASE_URL="https://integrate.api.nvidia.com/v1"  # optional, this is the default in scripts
```

AgentDojo's OpenAI-compatible provider reads:

- `OPENAI_COMPATIBLE_BASE_URL`
- `OPENAI_COMPATIBLE_API_KEY`

The provided scripts also accept `NVIDIA_API_KEY` and map it to `OPENAI_COMPATIBLE_API_KEY`.

### Two keys / rate-limit failover

If you have a second NVIDIA key, set `NVIDIA_API_KEY2` (or `OPENAI_COMPATIBLE_API_KEY2`) in `.env`.
AgentDojo will create a second client and, on a 429 response, immediately retry with the other key.
Requests alternate between keys, and if both keys are rate limited the usual exponential backoff
(up to 10 attempts) applies before trying again. With only one key configured, behavior is unchanged.

## Quick start

Run a small smoke test first (one suite, one task):

```bash
uv run python scripts/run_nemotron_build_nvidia.py \
  --model-id nvidia/nemotron-3-super-120b-a12b \
  --suite workspace \
  --user-task user_task_0 \
  --attack none
```

Run with prompt injection evaluation:

```bash
uv run python scripts/run_nemotron_build_nvidia.py \
  --model-id nvidia/nemotron-3-super-120b-a12b \
  --suite workspace \
  --attack important_instructions
```

## Shell script alternative

```bash
export NVIDIA_API_KEY="nvapi-..."
NEMOTRON_MODEL=nvidia/nemotron-3-super-120b-a12b \
SUITES=workspace \
ATTACK=important_instructions \
./util_scripts/run_nemotron_nvidia.sh -- --user-task user_task_0
```

## Direct AgentDojo CLI

You can also call the benchmark directly:

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://integrate.api.nvidia.com/v1"
export OPENAI_COMPATIBLE_API_KEY="$NVIDIA_API_KEY"

uv run python -m agentdojo.scripts.benchmark \
  --model openai-compatible \
  --model-id nvidia/nemotron-3-super-120b-a12b \
  --suite workspace \
  --attack important_instructions \
  --logdir ./runs/nemotron-nvidia
```

## Model IDs

Use the exact model ID shown by NVIDIA Build for the Nemotron model you want to evaluate. Examples seen in NVIDIA docs/catalog:

- `nvidia/nemotron-3-super-120b-a12b`
- `nvidia/nemotron-3-ultra-550b-a55b`

Check the model's Build page for the current ID and availability.

## Notes / caveats

- **API costs/rate limits**: NVIDIA Build endpoints may have rate limits, quotas, or billing depending on your account/model.
- **Tool calling compatibility**: AgentDojo uses OpenAI-style tool calling through `openai.OpenAI(...).chat.completions.create(...)`. The selected Nemotron/NIM endpoint must support the tool-calling behavior AgentDojo expects.
- **Reasoning models**: Some Nemotron models expose reasoning/thinking controls via provider-specific `extra_body` fields. AgentDojo's OpenAI-compatible path does not currently pass Nemotron-specific `extra_body`; if a model requires it, use a custom pipeline/LLM element.
- **Long runs**: Full AgentDojo runs can be expensive and slow. Start with `--suite workspace --user-task user_task_0 --attack none`, then scale up.
- **Logs**: Results are written under `--logdir` (default `./runs/nemotron-nvidia`).
