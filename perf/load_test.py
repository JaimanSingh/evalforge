"""
perf/load_test.py -- Async load test for the vLLM server.

Measures TTFT, TPOT, and total latency at varying concurrency levels.
Uses httpx.AsyncClient with streaming for precise first-byte timing.
All timing is client-side (Mac -> ngrok -> Colab GPU).

Results: perf/metrics.csv
"""
import sys
import os
import asyncio
import json
import csv
import datetime
import time

import httpx

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# generate() is the canonical sync client; imported so VLLM_URL / VLLM_MODEL
# are read through the single source of truth in serve/client.py.
# Async streaming below uses httpx directly -- the only way to time TTFT precisely.
from serve.client import generate, VLLM_URL, VLLM_MODEL  # noqa: F401

# ── Prompt sets ───────────────────────────────────────────────────────────────

SHORT = [
    "What is 2+2?",
    "Capital of France?",
    "Color of grass?",
]

_PARA = (
    "Quantum mechanics is a fundamental theory in physics that describes the behavior "
    "of matter and energy at the atomic and subatomic scales. It introduces concepts such "
    "as wave-particle duality, superposition, and entanglement that have no classical "
    "analogs. The wave function encodes all information about a quantum system, and its "
    "squared magnitude gives the probability of finding a particle at a given location. "
    "Heisenberg's uncertainty principle states that position and momentum of a particle "
    "cannot both be known with arbitrary precision simultaneously. Quantum entanglement "
    "links particles so that measuring one instantly determines the state of another, "
    "regardless of the distance between them. These properties underlie technologies such "
    "as quantum computing, quantum cryptography, and quantum sensing. Schrodinger's equation "
    "governs the time evolution of quantum states in non-relativistic systems. The Copenhagen "
    "interpretation holds that physical quantities do not have definite values until measured, "
    "while alternative interpretations such as many-worlds offer different ontological "
    "accounts of the same formalism. Despite its predictive success, quantum mechanics "
    "remains philosophically controversial and does not yet unify with general relativity "
    "into a complete theory of quantum gravity. Applications include lasers, semiconductors, "
    "magnetic resonance imaging, and the transistors underpinning all modern electronics. "
)
# Two repetitions -> ~480-500 tokens for Qwen tokenizer
_LONG_PROMPT = (_PARA * 2).rstrip() + "\n\nExplain the above concepts in detail:"
LONG = [_LONG_PROMPT] * 3

# ── Streaming helper ─────────────────────────────────────────────────────────

_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "text/event-stream",
    "ngrok-skip-browser-warning": "true",
}


async def async_stream_generate(client, prompt, max_tokens=64, stop=None):
    """
    POST one streaming completion request; return timing metrics.

    TTFT  = time from request send to first non-empty token chunk.
    TPOT  = mean inter-token interval for tokens after the first
            = (time_of_last_token - time_of_first_token) / (n_tokens - 1).
    """
    payload = {
        "model": VLLM_MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
    }
    if stop:
        payload["stop"] = stop

    t_start = time.perf_counter()
    t_chunks = []   # perf_counter timestamp for each non-empty token chunk
    n_tokens = 0
    success = False

    try:
        async with client.stream(
            "POST",
            f"{VLLM_URL}/v1/completions",
            json=payload,
            headers=_HEADERS,
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                token_text = chunk.get("choices", [{}])[0].get("text", "")
                if token_text:
                    t_chunks.append(time.perf_counter())
                    n_tokens += 1
        success = True
    except Exception as exc:
        print(f"  [warn] request failed: {exc}")

    t_end = time.perf_counter()

    ttft_ms = (t_chunks[0] - t_start) * 1000 if t_chunks else 0.0
    if len(t_chunks) > 1:
        tpot_ms = (t_chunks[-1] - t_chunks[0]) / (len(t_chunks) - 1) * 1000
    else:
        tpot_ms = 0.0
    total_latency_ms = (t_end - t_start) * 1000

    return {
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "n_tokens": n_tokens,
        "success": success,
    }


# ── Experiment runner ─────────────────────────────────────────────────────────

async def run_experiment(client, name, prompts, concurrency, n_total=20,
                         max_tokens=64, stop=None):
    """Run n_total requests in batches of `concurrency`, cycling through prompts."""
    prompt_seq = [prompts[i % len(prompts)] for i in range(n_total)]
    rows = []

    for batch_start in range(0, n_total, concurrency):
        batch = prompt_seq[batch_start: batch_start + concurrency]
        coros = [
            async_stream_generate(client, p, max_tokens=max_tokens, stop=stop)
            for p in batch
        ]
        results = await asyncio.gather(*coros, return_exceptions=True)

        for prompt, result in zip(batch, results):
            if isinstance(result, Exception):
                result = {
                    "ttft_ms": 0.0, "tpot_ms": 0.0,
                    "total_latency_ms": 0.0, "n_tokens": 0, "success": False,
                }
            rows.append({
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "experiment": name,
                "prompt_length": len(prompt),
                "concurrency": concurrency,
                **result,
            })

    return rows


# ── Summary printer ──────────────────────────────────────────────────────────

def _pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(int(len(s) * p / 100), len(s) - 1)]


def _print_summary(rows):
    by_exp = {}
    for row in rows:
        by_exp.setdefault(row["experiment"], []).append(row)

    header = (
        f"{'Experiment':<26} {'C':>3} {'N':>4}"
        f" {'Avg TTFT':>10} {'P95 Lat':>10} {'Avg TPOT':>10}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")

    for exp in sorted(by_exp):
        good = [r for r in by_exp[exp] if r["success"]]
        if not good:
            continue
        avg_ttft = sum(r["ttft_ms"] for r in good) / len(good)
        p95_lat = _pct([r["total_latency_ms"] for r in good], 95)
        avg_tpot = sum(r["tpot_ms"] for r in good) / len(good)
        c = good[0]["concurrency"]
        print(
            f"{exp:<26} {c:>3} {len(good):>4}"
            f" {avg_ttft:>9.1f}ms {p95_lat:>9.1f}ms {avg_tpot:>9.1f}ms"
        )

    print(sep)


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    all_rows = []

    async with httpx.AsyncClient(timeout=180.0) as client:

        # ── Matrix: concurrency × prompt_set ─────────────────────────────────
        for concurrency in [1, 5, 10]:
            for tag, prompts in [("short", SHORT), ("long", LONG)]:
                name = f"{tag}_c{concurrency}"
                print(f"Running {name}  (concurrency={concurrency}, n=20) ...")
                rows = await run_experiment(
                    client, name, prompts,
                    concurrency=concurrency, n_total=20, max_tokens=64,
                )
                all_rows.extend(rows)
                ok = sum(1 for r in rows if r["success"])
                print(f"  -> {ok}/20 succeeded")

        # ── Prefix-caching warmup (server-side KV cache reuse) ────────────────
        # Run the same SHORT prompt 5 times sequentially. The first call is
        # cold; subsequent calls may hit vLLM's automatic prefix cache, which
        # reuses KV states for the repeated prompt prefix and lowers TTFT.
        print("Running cache_test (5 x SHORT[0], sequential) ...")
        for rep in range(5):
            r = await async_stream_generate(client, SHORT[0], max_tokens=64)
            all_rows.append({
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "experiment": f"cache_test_rep{rep}",
                "prompt_length": len(SHORT[0]),
                "concurrency": 1,
                **r,
            })

        # ── Stop-sequence test ────────────────────────────────────────────────
        print("Running stop_seq_test (LONG[0]: no_stop vs stop_period) ...")
        for stop_tag, stop_val in [("no_stop", None), ("stop_period", ["."])]:
            r = await async_stream_generate(
                client, LONG[0], max_tokens=64, stop=stop_val,
            )
            all_rows.append({
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "experiment": f"stop_seq_{stop_tag}",
                "prompt_length": len(LONG[0]),
                "concurrency": 1,
                **r,
            })

    # ── Write CSV ─────────────────────────────────────────────────────────────
    _METRICS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics.csv")
    fieldnames = [
        "timestamp", "experiment", "prompt_length", "concurrency",
        "ttft_ms", "tpot_ms", "total_latency_ms", "n_tokens", "success",
    ]
    with open(_METRICS, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} rows -> {_METRICS}")
    _print_summary(all_rows)


if __name__ == "__main__":
    asyncio.run(main())
