# Mercor LLM Systems & Evaluation Take-Home

A scaled-down LLM evaluation pipeline built around vLLM + 
lm-evaluation-harness. Five parts: serving, evaluation, performance, 
guardrails, and an inference-time benchmark improvement.

## Headline result

**Lifted MMLU elementary_mathematics from 32.3% to 51.1% (+18.8 pp, 
95% CI [+12.2, +25.7], p<0.0001) using only 5-shot chain-of-thought 
prompting on a frozen 0.5B model.** Full report in 
[`improve/report.md`](improve/report.md).

## Architecture

- **Local Mac**: all code, all clients, eval harness, load tests, 
  guardrails, improvement experiments
- **Remote GPU (Google Colab T4)**: runs `vllm serve 
  Qwen/Qwen2.5-0.5B-Instruct`, exposed via ngrok HTTPS tunnel
- All requests go to `{VLLM_URL}/v1/completions` (OpenAI-compatible)
- Single source of truth for the URL: `.env` → `serve/client.py`

## Quickstart

```bash
# 1. Start vLLM server (Colab notebook, see colab_server.ipynb)
#    Paste the ngrok URL into .env as VLLM_URL=

# 2. Setup local env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Verify
make sample          # Part A: 3 sample generations
make concurrency     # Part A: 10 concurrent requests, batching ratio
make eval-custom     # Part B: 15-question custom benchmark
make eval-mmlu       # Part B: MMLU subset (~30s)
make eval-hellaswag  # Part B: HellaSwag-200 (~30s)
make perf            # Part C: load test, writes perf/metrics.csv
make validate        # Part D: determinism + schema validation
make improve         # Part E: full ablation (~25 min)
```

## Layout

| Folder | Part | What's inside |
|--------|------|---------------|
| `serve/`        | A | vLLM client (`client.py`), sample script, concurrency test |
| `eval_runner/`  | B | lm-eval-harness wrapper (`vllm_model.py`), runner, custom benchmark, SQLite cache |
| `perf/`         | C | Async load generator, metrics CSV, analysis notebook |
| `guardrails/`   | D | Determinism test, schema validator, README documenting where determinism breaks |
| `improve/`      | E | Data prep, prompt optimizer, 4-condition runner, paired bootstrap analyzer, full report |

## Results summary

| Part | Deliverable | Result |
|------|-------------|--------|
| A    | vLLM client + concurrency | 9.97× batching ratio on 10 concurrent requests |
| B    | lm-eval integration | HellaSwag 42.5%, MMLU bio 51%, MMLU math 32.3%, custom benchmark 80% |
| C    | Performance characterization | TTFT 681ms (long) vs 677ms (short); P95 latency stays flat 1148→1225 ms across 1→10× concurrency (continuous batching working) |
| D    | Determinism + validation | 3/3 byte-identical sequential outputs at temp=0, seed=42; schema validator correctly flags 3/15 model errors on custom benchmark |
| E    | Benchmark lift | **+18.8 pp on MMLU elementary_math via 5-shot CoT (p<0.0001)** |

## Key design decisions

- **Hosted GPU via ngrok tunnel** rather than local CPU vLLM. CPU vLLM 
  on Apple Silicon is unsupported officially and would invalidate the 
  performance-comparison parts of the assignment. Colab T4 + ngrok cost 
  ~$0 (free tier) and finished the entire eval suite in <30 minutes 
  wall-clock.
- **Single client module (`serve/client.py`)** as the only HTTP entry 
  point to vLLM. Every other Part imports from it. This keeps decoding 
  defaults, environment variable loading, and timeout handling 
  consistent across eval, load testing, validation, and improvement code.
- **`/v1/completions` (not chat completions)** throughout — lm-eval-
  harness expects raw prompt completion semantics, and the chat 
  endpoint silently injects chat templates that break MMLU/HellaSwag scoring.
- **SQLite cache keyed by sha256(model + endpoint + prompt + decoding 
  params)** — re-running an eval is near-instant; cache invalidates 
  correctly when the ngrok URL changes (URL is part of the key).
- **Deterministic mode is opt-in** via `generate_deterministic()` 
  (temp=0, top_p=1, top_k=-1, seed=42). Documented in 
  `guardrails/README.md`: vLLM is *not* bit-exact deterministic across 
  different batch sizes due to floating-point reduction order, so 
  concurrent requests at temp=0 can occasionally diverge. We verified 
  determinism for *sequential* identical requests.

## Limitations & honest tradeoffs

- **Free-tier ngrok rate limit (~120 req/min)** bit Part C's load test 
  (long_c10 captured 10/20 requests, cache_test failed entirely). Part 
  E added a client-side 90 req/min limiter to avoid this. Documented in 
  `perf/analysis.ipynb`.
- **Tunneled inference** means absolute latencies are not 
  representative of bare-metal vLLM — they include HTTPS round-trip 
  through Colab → ngrok → user. Relative comparisons (concurrency 
  scaling, prompt-length effect, CoT speedup) are still valid.
- **GPU utilization metrics** are unavailable from the Mac client side 
  by design (the GPU is a remote Colab pod accessed only via the OpenAI 
  API). Documented in `perf/analysis.ipynb`.
- **n=378 (full elementary_math test split)** for Part E. Other MMLU 
  subjects untested; CoT generalization to e.g. high_school_biology 
  may differ.
- **Single seed.** Multi-seed sweep was excluded due to time + rate 
  limits. Deterministic decoding rules out within-seed variance.

## Tooling

- vLLM 0.x (Colab T4)
- lm-eval-harness 0.4.5
- openai 2.x SDK
- httpx for async streaming
- numpy / pandas / matplotlib for analysis
- pyngrok for tunneling

## Repository structure

```
mercor-llm-eval/
├── README.md              ← you are here
├── CLAUDE.md              ← build conventions
├── Makefile               ← all reproduction commands
├── requirements.txt
├── .env.example           ← copy to .env, paste your VLLM_URL
├── serve/                 ← Part A
├── eval_runner/           ← Part B
├── perf/                  ← Part C
├── guardrails/            ← Part D
├── improve/               ← Part E (most interesting)
└── results/               ← consolidated copies of key outputs
```