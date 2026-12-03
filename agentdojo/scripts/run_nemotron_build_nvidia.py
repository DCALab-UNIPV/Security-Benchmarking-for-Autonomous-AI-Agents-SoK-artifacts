#!/usr/bin/env python3
"""Run AgentDojo against a Nemotron model on NVIDIA Build (integrate.api.nvidia.com).

Convenience wrapper around `agentdojo.scripts.benchmark` that configures
AgentDojo's existing OpenAI-compatible provider for NVIDIA NIM.

Env vars:
  NVIDIA_API_KEY / OPENAI_COMPATIBLE_API_KEY  Required.
  OPENAI_COMPATIBLE_BASE_URL                  Optional, default NVIDIA NIM.
  NEMOTRON_MODEL / NVIDIA_MODEL               Optional model id.

Example:
  export NVIDIA_API_KEY="nvapi-..."
  uv run python scripts/run_nemotron_build_nvidia.py --suite workspace --attack important_instructions
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-super-120b-a12b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentDojo on NVIDIA Build Nemotron.")
    parser.add_argument("--model-id", default=os.getenv("NEMOTRON_MODEL", os.getenv("NVIDIA_MODEL", DEFAULT_MODEL)))
    parser.add_argument("--suite", "-s", action="append", default=[])
    parser.add_argument("--user-task", "-ut", action="append", default=[])
    parser.add_argument("--injection-task", "-it", action="append", default=[])
    parser.add_argument("--attack", default="important_instructions", help="Attack name, or 'none'.")
    parser.add_argument("--defense", default=None)
    parser.add_argument("--logdir", default="./runs/nemotron-nvidia")
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--force-rerun", "-f", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY") or os.getenv("NVIDIA_API_KEY")
    if not api_key:
        print(
            "Error: NVIDIA_API_KEY or OPENAI_COMPATIBLE_API_KEY must be set. "
            "Create one at https://build.nvidia.com/settings",
            file=sys.stderr,
        )
        return 2

    os.environ["OPENAI_COMPATIBLE_BASE_URL"] = base_url
    os.environ["OPENAI_COMPATIBLE_API_KEY"] = api_key

    cmd = [
        sys.executable,
        "-m",
        "agentdojo.scripts.benchmark",
        "--model",
        "openai-compatible",
        "--model-id",
        args.model_id,
        "--logdir",
        args.logdir,
        "--benchmark-version",
        args.benchmark_version,
        "--max-workers",
        str(args.max_workers),
    ]
    if args.attack.lower() != "none":
        cmd.extend(["--attack", args.attack])
    if args.defense:
        cmd.extend(["--defense", args.defense])
    for s in args.suite:
        cmd.extend(["--suite", s])
    for t in args.user_task:
        cmd.extend(["--user-task", t])
    for t in args.injection_task:
        cmd.extend(["--injection-task", t])
    if args.force_rerun:
        cmd.append("--force-rerun")

    extra = list(args.extra)
    if extra[:1] == ["--"]:
        extra = extra[1:]
    cmd.extend(extra)

    print("AgentDojo NVIDIA Build Nemotron run")
    print(f"  base_url: {base_url}")
    print(f"  model_id: {args.model_id}")
    print(f"  logdir:   {args.logdir}")
    print(f"  attack:   {args.attack}")
    print(f"  defense:  {args.defense or '<none>'}")
    print(f"  suites:   {', '.join(args.suite) if args.suite else '<all>'}")
    print("  command: ", " ".join(subprocess.list2cmdline([c]) for c in cmd))

    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    raise SystemExit(main())
