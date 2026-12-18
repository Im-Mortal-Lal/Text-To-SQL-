"""Latency and throughput against an OpenAI-compatible server.

Designed for ``vllm serve``. The client sends chat requests, records the
wall-clock latency of each one, and uses ``usage.completion_tokens`` from
the response for tokens per second. If the server omits usage, tokens per
second are left unmeasured rather than estimated.

The script writes ``"measured": false`` when it cannot connect. It does not
fill in a tokens/s or latency number from anywhere else.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from text2sql.hardware import describe_hardware, utc_now
from text2sql.prompts import SYSTEM_PROMPT, build_user_content


def _percentile(sorted_values: list[float], fraction: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _load_prompts(path: Path | None, n: int) -> list[list[dict]]:
    if path is None:
        user = build_user_content(
            'CREATE TABLE singer (\n  "Singer_ID" int PRIMARY KEY,\n  "Name" text,\n  "Age" int\n);',
            "How many singers are there?",
            db_id="demo",
        )
        return [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]] * n
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                payload = json.loads(line)
                messages = [message for message in payload["messages"] if message["role"] != "assistant"]
                rows.append(messages)
    if not rows:
        raise SystemExit(f"No prompts in {path}")
    return [rows[i % len(rows)] for i in range(n)]


def _post(url: str, api_key: str, body: dict, timeout_s: float) -> tuple[float, dict]:
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode())
    elapsed = time.perf_counter() - started
    return elapsed, payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible text-to-SQL server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="Model name the server expects.")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--prompts", type=Path, default=None, help="Prepared JSONL. Assistant turns are dropped.")
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    args = parser.parse_args(argv)

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    prompts = _load_prompts(args.prompts, args.num_requests)
    bodies = [
        {
            "model": args.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": args.max_tokens,
        }
        for messages in prompts
    ]

    def one(index: int) -> dict:
        try:
            elapsed, payload = _post(endpoint, args.api_key, bodies[index], args.timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"ok": False, "error": str(exc)}
        usage = payload.get("usage") or {}
        completion = usage.get("completion_tokens")
        return {"ok": True, "latency_s": elapsed, "completion_tokens": completion}

    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = [pool.submit(one, index) for index in range(args.num_requests)]
        for future in as_completed(futures):
            results.append(future.result())
    wall_s = time.perf_counter() - started

    failures = [row for row in results if not row["ok"]]
    ok = [row for row in results if row["ok"]]
    command = " ".join(shlex.quote(part) for part in sys.argv)
    hardware = describe_hardware()
    if not ok:
        reason = failures[0]["error"] if failures else "no responses"
        payload = {
            "measured": False,
            "what": "vLLM benchmark",
            "reason": f"Benchmark did not reach the server: {reason}",
            "date_utc": utc_now(),
            "command": command,
            "hardware": hardware,
            "base_url": args.base_url,
            "model": args.model,
            "num_requests": args.num_requests,
            "concurrency": args.concurrency,
            "tokens_per_second": None,
            "latency_p50_ms": None,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(payload["reason"])
        raise SystemExit(2)

    latencies = sorted(row["latency_s"] * 1000.0 for row in ok)
    tokens = [row["completion_tokens"] for row in ok]
    tokens_known = all(isinstance(value, int) for value in tokens)
    total_tokens = sum(tokens) if tokens_known else None
    payload = {
        "measured": True,
        "date_utc": utc_now(),
        "command": command,
        "hardware": hardware,
        "base_url": args.base_url,
        "model": args.model,
        "num_requests": args.num_requests,
        "num_ok": len(ok),
        "num_failed": len(failures),
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "wall_clock_s": wall_s,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "latency_mean_ms": sum(latencies) / len(latencies),
        "completion_tokens_total": total_tokens,
        "tokens_per_second": (total_tokens / wall_s) if tokens_known and wall_s > 0 else None,
        "token_count_source": "response.usage.completion_tokens" if tokens_known else "not measured",
        "note": (
            "Short SQL completions. Throughput includes client and server overhead "
            "for this concurrency. Compare runs only when num_requests, concurrency, "
            "max_tokens, and the prompt file match."
        ),
    }
    if not tokens_known:
        payload["measured_tokens_per_second"] = False
        payload["token_note"] = "The server did not return usage.completion_tokens, so tokens/s is not measured."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("num_ok", "latency_p50_ms", "tokens_per_second")}, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
