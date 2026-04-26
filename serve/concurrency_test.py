import asyncio
import time
import os
import sys

import httpx
from dotenv import load_dotenv

load_dotenv()

VLLM_URL = os.getenv("VLLM_URL")
VLLM_MODEL = os.getenv("VLLM_MODEL")

if not VLLM_URL:
    raise RuntimeError("VLLM_URL is not set in environment / .env")

PROMPT = "Explain the concept of machine learning in one sentence:"
MAX_TOKENS = 50
N = 10


async def single_request(client: httpx.AsyncClient, idx: int) -> dict:
    payload = {
        "model": VLLM_MODEL,
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
    }
    start = time.perf_counter()
    resp = await client.post(
        f"{VLLM_URL}/v1/completions",
        json=payload,
        headers={"Authorization": "Bearer EMPTY"},
    )
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - start) * 1000
    data = resp.json()
    tokens_generated = data["usage"]["completion_tokens"]
    return {"idx": idx, "latency_ms": elapsed_ms, "tokens": tokens_generated}


async def main():
    timeout = httpx.Timeout(120.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        wall_start = time.perf_counter()
        tasks = [single_request(client, i) for i in range(N)]
        results = await asyncio.gather(*tasks)
        wall_elapsed = (time.perf_counter() - wall_start) * 1000

    latencies = sorted(r["latency_ms"] for r in results)
    total_tokens = sum(r["tokens"] for r in results)
    sum_latencies = sum(latencies)
    throughput = total_tokens / (wall_elapsed / 1000)

    print(f"{'=' * 60}")
    print(f"CONCURRENCY TEST — {N} simultaneous requests")
    print(f"{'=' * 60}")
    print(f"\nPer-request latencies (sorted):")
    for i, lat in enumerate(latencies, 1):
        print(f"  Request {i:2d}: {lat:8.1f} ms")

    print(f"\nTotal wall-clock time : {wall_elapsed:,.1f} ms")
    print(f"Sum of latencies      : {sum_latencies:,.1f} ms")
    print(
        f"  (ratio {sum_latencies / wall_elapsed:.2f}x — "
        f"values >1 indicate requests were batched)"
    )
    print(f"\nTotal tokens generated: {total_tokens}")
    print(f"Throughput            : {throughput:.1f} tokens/sec")


if __name__ == "__main__":
    asyncio.run(main())
