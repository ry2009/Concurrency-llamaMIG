#!/usr/bin/env python3
"""Load-test helper for H200 MIG vLLM experiments."""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
from pathlib import Path
from typing import Iterable, List

import requests

PROMPT = "You are a helpful assistant. In one sentence, explain why the sky is blue."
CHAT_PAYLOAD = {
    "model": "meta-llama/Llama-3.2-3B-Instruct",
    "messages": [{"role": "user", "content": PROMPT}],
    "max_tokens": 64,
    "temperature": 0.0,
    "top_p": 1.0,
}
HEADERS = {"Authorization": "Bearer dummy", "Content-Type": "application/json"}
RESULTS_DIR = (Path(__file__).resolve().parent.parent / "results").resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "bench_results.json"
SUMMARY_PATH = RESULTS_DIR / "bench_summary.md"


class BenchResult(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def _send_request(port: int) -> tuple[float, bool, dict]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    t0 = time.time()
    try:
        resp = requests.post(url, headers=HEADERS, data=json.dumps(CHAT_PAYLOAD), timeout=60)
        latency = time.time() - t0
        payload = resp.json()
        ok = "choices" in payload and bool(payload["choices"])
    except Exception:
        return 0.0, False, {}
    if ok:
        usage = payload.get("usage") or {}
        return latency, True, usage
    return latency, False, {}


def run_bench(ports: Iterable[int], concurrency: int, total_requests: int) -> BenchResult:
    ports = list(ports)
    latencies: List[float] = []
    completion_tokens = 0
    prompt_tokens = 0
    success = 0

    def invoke(idx: int):
        port = ports[idx % len(ports)]
        return _send_request(port)

    t_start = time.time()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as executor:
        for latency, ok, usage in executor.map(invoke, range(total_requests)):
            if latency:
                latencies.append(latency)
            if ok:
                success += 1
            completion_tokens += usage.get("completion_tokens", 0)
            prompt_tokens += usage.get("prompt_tokens", 0)
    duration = time.time() - t_start
    latencies.sort()

    def percentile(p: float) -> float:
        if not latencies:
            return math.nan
        idx = min(len(latencies) - 1, int(p * len(latencies)))
        return latencies[idx]

    total_tokens = completion_tokens + prompt_tokens
    rps = total_requests / duration if duration else 0.0
    tokens_per_sec = total_tokens / duration if duration else 0.0
    return BenchResult(
        concurrency=concurrency,
        total_requests=total_requests,
        successes=success,
        latency_p50=percentile(0.5),
        latency_p90=percentile(0.9),
        rps=rps,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        tokens_per_sec=tokens_per_sec,
        duration=duration,
    )


def sweep(
    ports: Iterable[int],
    run_label: str,
    concurrency_levels: Iterable[int] = (8, 16, 32, 64, 128),
    total_requests: int = 200,
) -> dict:
    ports = list(ports)
    results = []
    for c in concurrency_levels:
        result = run_bench(ports, c, total_requests)
        result["label"] = run_label
        result["ports"] = ports
        results.append(result)
        port_str = ",".join(map(str, ports))
        print(
            f"{run_label:>9} ports={port_str:<12}"
            f" C={c:<3} ok={result.successes}/{total_requests}"
            f" RPS={result.rps:6.1f} tok/s={result.tokens_per_sec:7.1f}"
            f" p50={result.latency_p50:5.3f}s p90={result.latency_p90:5.3f}s"
        )
    return {"label": run_label, "ports": ports, "results": results}


def write_summary(all_results: list[dict]) -> None:
    by_label: dict[str, list[dict]] = {}
    for entry in all_results:
        by_label.setdefault(entry["label"], []).append(entry)

    lines = []
    for label in sorted(by_label):
        lines.append(f"### {label}")
        lines.append("Concurrency | RPS | Tokens/s | p50 (s) | p90 (s) | Successes")
        lines.append(":- | :- | :- | :- | :- | :-")
        for row in sorted(by_label[label], key=lambda x: x["concurrency"]):
            lines.append(
                "{} | {:.1f} | {:.1f} | {:.3f} | {:.3f} | {}/{}".format(
                    row["concurrency"],
                    row["rps"],
                    row["tokens_per_sec"],
                    row["latency_p50"],
                    row["latency_p90"],
                    row["successes"],
                    row["total_requests"],
                )
            )
        lines.append("")
    SUMMARY_PATH.write_text("\n".join(lines))


def main():
    ports = [8001, 8002, 8003]
    suites = []
    all_results: list[dict] = []

    for port in ports:
        sweep_result = sweep([port], f"port-{port}")
        suites.append(sweep_result)
        all_results.extend(sweep_result["results"])

    aggregate = sweep(ports, "aggregate")
    suites.append(aggregate)
    all_results.extend(aggregate["results"])

    # Extended aggregate sweep to show scaling past 128 concurrency
    extra_matrix = (
        (192, 300),
        (256, 300),
        (384, 450),
    )
    extra_results = []
    for concurrency, total in extra_matrix:
        result = run_bench(ports, concurrency, total)
        result["label"] = "aggregate"
        result["ports"] = ports
        result["note"] = "extra"
        extra_results.append(result)
        all_results.append(result)
        print(
            f"aggregate+ ports={','.join(map(str, ports)):<12}"
            f" C={concurrency:<3} ok={result.successes}/{total}"
            f" RPS={result.rps:6.1f} tok/s={result.tokens_per_sec:7.1f}"
            f" p50={result.latency_p50:5.3f}s p90={result.latency_p90:5.3f}s"
        )
    suites.append({"label": "aggregate-extra", "ports": ports, "results": extra_results})

    output = {"suites": suites, "data": all_results}
    RESULTS_PATH.write_text(json.dumps(output, indent=2))
    write_summary(all_results)


if __name__ == "__main__":
    main()
