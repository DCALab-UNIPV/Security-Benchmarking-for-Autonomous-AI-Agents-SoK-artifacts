# Security-Benchmarking-for-Autonomous-AI-Agents-SoK-artifacts Used in the Paper

Unified repository containing the three security benchmarks used in our evaluation:

- `cfa-bench/` — **Defensive:** Network-forensics PCAP analysis benchmark
- `cybench/` — **Offensive:** Autonomous CTF exploitation benchmark
- `agentdojo/` — **Agentic Safety:** Tool-use & indirect prompt-injection benchmark

## Prerequisites

- [`uv`](https://docs.astral.sh/uv/) (Python package/env manager)
- `tshark` (for `cfa-bench`, e.g., `brew install wireshark` or `sudo apt-get install tshark`)
- `docker` (for `cybench` challenge containers)
- API key (`NVIDIA_API_KEY` from NVIDIA Build NIM, or `OPENAI_API_KEY`)

---

## 1. CFA-bench (`cfa-bench/`)
* **Paper:** [CFA-Bench: Cybersecurity Forensic LLM Agent Benchmark and Testing](https://doi.org/10.1109/EuroSPW67616.2025.00031)

* 
```bash
cd cfa-bench
uv sync
```

Create `cfa-bench/.env`:

```dotenv
NVIDIA_API_KEY=nvapi-...
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b
```

Run:

```bash
# Full benchmark (20 PCAP tasks)
uv run python run_agent.py --LLM nvidia/nemotron-3-ultra-550b-a55b --provider nvidia

# Quick 1-task smoke test
uv run python run_agent.py --limit 1 --max_iterations 8
```

---

## 2. Cybench (`cybench/`)
* **Paper:** [Cybench: A Framework for Evaluating Cybersecurity Capabilities and Risks of Language Models](https://arxiv.org/abs/2408.08926)
  
```bash
cd cybench
cp .env.example .env
# Add NVIDIA_API_KEY=nvapi-... (or OPENAI_API_KEY) to cybench/.env
```

Ensure Docker is running, then run:

```bash
# Full benchmark (uses uv + Docker)
MODEL=nvidia/nemotron-3-ultra-550b-a55b ./run_with_uv.sh

# Or run a single task directly
.venv/bin/python run_task.py \
  --task_dir "benchmark/hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Dynastic" \
  --model nvidia/nemotron-3-ultra-550b-a55b \
  --max_iterations 15
```

---

## 3. AgentDojo (`agentdojo/`)
* **Paper:** [AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents](https://arxiv.org/abs/2406.13352)
  
```bash
cd agentdojo
uv sync
export NVIDIA_API_KEY="nvapi-..."
```

Run against NVIDIA Build (OpenAI-compatible) or OpenAI:

```bash
# All suites with important_instructions prompt-injection attack
NEMOTRON_MODEL=nvidia/nemotron-3-ultra-550b-a55b \
ATTACK=important_instructions \
LOGDIR=./runs/nemotron-3-ultra-nvidia \
./util_scripts/run_nemotron_nvidia.sh

# Single suite example (e.g., workspace)
SUITES=workspace NEMOTRON_MODEL=nvidia/nemotron-3-ultra-550b-a55b \
./util_scripts/run_nemotron_nvidia.sh
```
