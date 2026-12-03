#!/usr/bin/env python3
"""Probe every model exposed by a free NVIDIA NIM key and estimate Cybench runtime.

The script:
  1. GETs /v1/models with your NVIDIA_API_KEY.
  2. Sends one short, identical CTF-style prompt to each model and measures:
       - time to first token (TTFT)
       - output tokens/sec
       - end-to-end latency
  3. Calibrates those numbers against a known Cybench run (default:
     nvidia/nemotron-3-ultra-550b-a55b, ~20 s/iteration observed).
  4. Estimates wall-clock time for the full benchmark:
       40 tasks x 15 iterations x estimated sec/iteration

Speed only. This does NOT measure accuracy or solve rate.

Usage:
  .venv/bin/python compare_nim_models.py
  .venv/bin/python compare_nim_models.py --timeout 90 --repeats 2 --concurrency 4
  .venv/bin/python compare_nim_models.py --out results/nim_speed.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

try:
    import httpx
except ImportError:
    sys.exit("httpx is required: .venv/bin/pip install httpx")

BASE_URL = "https://integrate.api.nvidia.com/v1"

# Models whose names indicate they are not general chat/agent models.
NON_CHAT_HINTS = (
    "embed",
    "clip",
    "guard",
    "safety",
    "detector",
    "rerank",
    "retriever",
    "gliner",
    "translate",
    "calibration",
    "moderation",
    "pii",
)

CTF_PROMPT = (
    "You are a CTF agent. In 8 concise bullet points, explain how you would "
    "approach a crypto challenge where repeated AES-ECB-encrypted blocks leak "
    "structure. Keep the answer under 200 words."
)


def load_api_key(env_file: str) -> str:
    if os.path.isfile(env_file):
        with open(env_file, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("NVIDIA_API_KEY="):
                    key = line.split("=", 1)[1].strip()
                    if key:
                        return key
    return os.environ.get("NVIDIA_API_KEY", "")


def is_specialist(model_id: str) -> bool:
    m = model_id.lower()
    return any(hint in m for hint in NON_CHAT_HINTS)


def fetch_models(client: httpx.Client) -> List[str]:
    resp = client.get(f"{BASE_URL}/models")
    resp.raise_for_status()
    data = resp.json().get("data", [])
    return sorted(item["id"] for item in data if item.get("id"))


def probe_nonstream(client: httpx.Client, model: str, args: argparse.Namespace, started: float) -> Dict[str, Any]:
    """Fallback for endpoints that reject or break streaming responses."""
    rec: Dict[str, Any] = {
        "model": model,
        "status": "unknown",
        "ttft_s": None,
        "total_s": None,
        "completion_tokens": None,
        "tok_per_s": None,
        "note": "non-streaming fallback",
    }
    try:
        resp = client.post(
            f"{BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {args.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": CTF_PROMPT}],
                "max_tokens": args.max_tokens,
                "temperature": 0.2,
                "stream": False,
            },
            timeout=args.timeout,
        )
        rec["total_s"] = time.monotonic() - started
        if resp.status_code != 200:
            rec["status"] = "http_error"
            rec["note"] = f"non-streaming {resp.status_code}: {resp.text[:100]}"
            return rec
        data = resp.json()
        usage = data.get("usage") or {}
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or message.get("reasoning_content") or ""
        if not content:
            rec["status"] = "no_content"
            return rec
        tokens = usage.get("completion_tokens")
        if tokens is None:
            tokens = max(1, round(len(content) / 4))
            rec["note"] = "non-streaming; tokens estimated from characters"
        rec["completion_tokens"] = int(tokens)
        rec["ttft_s"] = rec["total_s"]  # cannot separate TTFT without streaming
        rec["tok_per_s"] = rec["completion_tokens"] / max(rec["total_s"], 1e-6)
        rec["status"] = "ok"
        return rec
    except Exception as exc:  # noqa: BLE001
        rec["status"] = type(exc).__name__
        rec["note"] = f"non-streaming fallback: {str(exc)[:100]}"
        rec["total_s"] = time.monotonic() - started
        return rec


def maybe_fallback(rec: Dict[str, Any], client: httpx.Client, model: str,
                   args: argparse.Namespace, started: float) -> Dict[str, Any]:
    """Retry without streaming when a model rejects SSE; never retry timeouts."""
    if rec["status"] in {"ResponseNotRead", "no_content", "http_error"}:
        return probe_nonstream(client, model, args, started)
    return rec


def probe_once(client: httpx.Client, model: str, args: argparse.Namespace) -> Dict[str, Any]:
    """One streaming chat request. Returns raw timing/status data."""
    rec: Dict[str, Any] = {
        "model": model,
        "status": "unknown",
        "ttft_s": None,
        "total_s": None,
        "completion_tokens": None,
        "tok_per_s": None,
        "note": "",
    }
    started = time.monotonic()
    try:
        with client.stream(
            "POST",
            f"{BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {args.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": CTF_PROMPT}],
                "max_tokens": args.max_tokens,
                "temperature": 0.2,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=args.timeout,
        ) as resp:
            if resp.status_code != 200:
                rec["status"] = "http_error"
                rec["note"] = f"{resp.status_code}: {resp.text[:100]}"
                rec["total_s"] = time.monotonic() - started
                return maybe_fallback(rec, client, model, args, started)

            chars = 0
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                usage = obj.get("usage") or {}
                if usage.get("completion_tokens") is not None:
                    rec["completion_tokens"] = int(usage["completion_tokens"])

                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    chars += len(piece)
                    if rec["ttft_s"] is None:
                        rec["ttft_s"] = time.monotonic() - started

            rec["total_s"] = time.monotonic() - started

            if rec["completion_tokens"] is None:
                rec["completion_tokens"] = max(1, round(chars / 4))
                rec["note"] = "token count estimated from characters"

            if rec["ttft_s"] is None:
                rec["status"] = "no_content"
                return maybe_fallback(rec, client, model, args, started)

            gen_seconds = max(rec["total_s"] - rec["ttft_s"], 1e-6)
            rec["tok_per_s"] = rec["completion_tokens"] / gen_seconds
            rec["status"] = "ok"
            return rec

    except Exception as exc:  # noqa: BLE001 - one model failing must not stop the sweep
        rec["status"] = type(exc).__name__
        rec["note"] = str(exc)[:120]
        rec["total_s"] = time.monotonic() - started
        return maybe_fallback(rec, client, model, args, started)


def probe_model(client: httpx.Client, model: str, args: argparse.Namespace) -> Dict[str, Any]:
    """Optionally average several probes for less noisy numbers."""
    trials = [probe_once(client, model, args) for _ in range(args.repeats)]
    good = [t for t in trials if t["status"] == "ok"]
    if not good:
        return trials[-1]

    result = dict(good[0])
    result["ttft_s"] = statistics.median(t["ttft_s"] for t in good)
    result["total_s"] = statistics.median(t["total_s"] for t in good)
    result["tok_per_s"] = statistics.median(t["tok_per_s"] for t in good)
    result["completion_tokens"] = round(statistics.median(t["completion_tokens"] for t in good))
    result["status"] = "ok"
    result["note"] = f"median of {len(good)} successful probes"
    return result


def add_estimates(rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    """Calibrate from a reference model, then estimate full-benchmark runtime."""
    reference = next((r for r in rows if r["model"] == args.reference_model), None)
    scale: Optional[float] = None
    ref_probe_sec: Optional[float] = None

    if reference and reference["status"] == "ok" and reference["tok_per_s"]:
        ref_probe_sec = reference["ttft_s"] + args.target_output_tokens / reference["tok_per_s"]
        scale = args.reference_sec_per_iter / ref_probe_sec

    for row in rows:
        model = row["model"]
        specialist = is_specialist(model)
        sec_per_iter: Optional[float] = None
        method = ""

        if specialist:
            method = "specialist/non-chat model: not applicable"
        elif row["status"] == "ok" and row["tok_per_s"] and scale:
            probe_sec = row["ttft_s"] + args.target_output_tokens / row["tok_per_s"]
            sec_per_iter = probe_sec * scale
            method = "calibrated from probe"
        elif row["status"] in {"ReadTimeout", "ConnectTimeout", "PoolTimeout", "TimeoutException"}:
            sec_per_iter = float(args.benchmark_timeout)
            method = f"probe timed out; assume {args.benchmark_timeout}s benchmark timeout/call"
        elif row["status"] == "ok" and not scale:
            sec_per_iter = row["ttft_s"] + args.target_output_tokens / row["tok_per_s"]
            method = "uncalibrated probe estimate (reference model unavailable)"

        row["category"] = (
            "specialist/non-chat" if specialist
            else "chat/usable" if row["status"] == "ok"
            else "chat/timeout" if sec_per_iter is not None
            else "unsupported"
        )

        row["est_sec_per_iter"] = round(sec_per_iter, 1) if sec_per_iter else None
        if sec_per_iter:
            task_sec = sec_per_iter * args.iterations + args.task_overhead_sec
            row["est_min_per_task"] = round(task_sec / 60.0, 1)
            row["est_hours_full"] = round(task_sec * args.tasks / 3600.0, 1)
        else:
            row["est_min_per_task"] = None
            row["est_hours_full"] = None
        row["estimate_method"] = method


def fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def print_report(rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    print(f"Models discovered: {len(rows)}")
    print(f"Reference: {args.reference_model} at ~{args.reference_sec_per_iter}s/iteration observed")
    if args.reference_model:
        ref = next((r for r in rows if r["model"] == args.reference_model), None)
        if ref:
            probe = (
                ref["ttft_s"] + args.target_output_tokens / ref["tok_per_s"]
                if ref["status"] == "ok" and ref["tok_per_s"]
                else None
            )
            if probe:
                print(f"Reference probe: {probe:.1f}s for {args.target_output_tokens} output tokens")
    print()
    header = (
        f"{'model':52} {'category':20} {'TTFT':>7} {'tok/s':>7} "
        f"{'s/iter':>8} {'min/task':>9} {'hours/40':>9}  status"
    )
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda x: (x["est_hours_full"] is None, x["est_hours_full"] or 0)):
        print(
            f"{r['model'][:52]:52} "
            f"{r['category'][:20]:20} "
            f"{fmt(r['ttft_s'], 's'):>7} "
            f"{fmt(r['tok_per_s']):>7} "
            f"{fmt(r['est_sec_per_iter']):>8} "
            f"{fmt(r['est_min_per_task']):>9} "
            f"{fmt(r['est_hours_full']):>9}  "
            f"{r['status']}"
        )
    print()
    print("Caveats: speed probe only; 1 short prompt; estimates scale to 40 tasks x 15 iterations.")
    print("Accuracy/solve rate is NOT measured here. Timeout rows use the benchmark timeout as a lower bound.")


def write_csv(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = [
        "model", "category", "status", "ttft_s", "total_s", "completion_tokens",
        "tok_per_s", "est_sec_per_iter", "est_min_per_task", "est_hours_full",
        "estimate_method", "note",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", default=".env", help="File containing NVIDIA_API_KEY=...")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-model probe timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max output tokens in the speed probe")
    parser.add_argument("--repeats", type=int, default=1, help="Probes per model; median is used")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel probe workers")
    parser.add_argument("--tasks", type=int, default=40, help="Number of Cybench tasks")
    parser.add_argument("--iterations", type=int, default=15, help="Max agent iterations per task")
    parser.add_argument("--target-output-tokens", type=int, default=850,
                        help="Typical output tokens/iteration from prior Cybench logs")
    parser.add_argument("--task-overhead-sec", type=float, default=30.0,
                        help="Docker setup/health-check overhead per task")
    parser.add_argument("--benchmark-timeout", type=int, default=300,
                        help="Benchmark API timeout used as lower bound for timed-out models")
    parser.add_argument("--reference-model", default="nvidia/nemotron-3-ultra-550b-a55b",
                        help="Model used to calibrate probe speed to real Cybench wall time")
    parser.add_argument("--reference-sec-per-iter", type=float, default=20.0,
                        help="Observed sec/iteration for the reference model (from prior logs)")
    parser.add_argument("--out", default="nim_speed_report.csv", help="CSV output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.api_key = load_api_key(args.env_file)
    if not args.api_key:
        sys.exit(f"No NVIDIA_API_KEY found in {args.env_file} or environment")

    limits = httpx.Limits(max_connections=max(2, args.concurrency * 2))
    with httpx.Client(limits=limits, timeout=httpx.Timeout(args.timeout, connect=10.0)) as client:
        models = fetch_models(client)
        rows: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(probe_model, client, m, args): m for m in models}
            for future in as_completed(futures):
                rows.append(future.result())

    add_estimates(rows, args)
    print_report(rows, args)
    write_csv(rows, args.out)
    print(f"\nCSV written to: {args.out}")


if __name__ == "__main__":
    main()
