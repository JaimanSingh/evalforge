# EvalForge · LLM Evaluation & Inference Optimization

**How much can a small language model’s score improve with frozen weights, and what explains the gain?**

On 378 MMLU Elementary Mathematics questions, Qwen2.5-0.5B-Instruct scored **32.3% with answer-letter likelihoods** and **51.1% with five worked examples**. That’s 71 more correct answers, a gain of **18.8 percentage points** (95% paired bootstrap interval **+12.2 to +25.7**), or **58.2% relative**.

The comparison changes both the prompt and the scoring method. To understand the gain, EvalForge records the response, extracted answer, correctness and elapsed time for each question. That makes it possible to trace a missed point back to the model output.

[Technical report](improve/report.md) · [Prediction files](improve/) · [Performance notebook](perf/analysis.ipynb) · [Reproduce the analysis](#reproduce-the-analysis)

![Outcomes for four strategies on 378 questions each. Five-shot reasoning produced 193 correct answers, 165 wrong letters and 20 responses without an extracted letter.](docs/outcomes.svg)

## When the model gets the math right and scores zero

For [question 8](improve/data.json#L99-L110), the model had to subtract **16.5 from 142.76**. Choice **D** was **126.26**.

| Prompt | End of the saved response | Extractor | Score |
|---|---|---|---:|
| [Zero-shot reasoning](improve/results_cot_0.json#L75-L81) | “The answer is 126.26.” | `X` (no letter) | 0 |
| [Five worked examples](improve/results_cot_5.json#L75-L81) | “This gives us 126.26. The answer is D.” | `D` | 1 |

Both responses contain the right number. Only the second supplies the letter the [scorer](improve/infer.py) expects. This is why the pipeline needs two measurements — **how often an answer can be extracted** and **how often it is correct**.

### Where did the 55 extra correct answers come from?

The two chain-of-thought (CoT) prompts share the same 200-token limit and letter extractor. Moving from zero to five examples raised extraction success from **79.1% to 94.7%** and the number of correct answers from **138 to 193**.

- **+22** on the 285 questions where the extractor found a letter for both prompts. Accuracy rose from 45.6% to 53.3%.
- **+33** on questions where the extractor found a letter for only one prompt. Five-shot gained 41 correct answers and lost 8.

That split describes where scores changed. It cannot isolate how much better the model reasoned. For example, on question 114 the five-shot prompt replaced a correct reading-rate calculation with a unit error. [See the paired analysis and counterexamples](improve/report.md#where-the-55-additional-points-came-from).

**Engineering takeaway.** Before changing models, inspect responses the scorer rejects. On a separate 15-question benchmark, [rescoring the same text](guardrails/README.md#same-responses-different-scores) changed the recorded score from 0/15 to 12/15 without another inference call.

## How the system works

```mermaid
flowchart TD
    A["Qwen2.5-0.5B-Instruct · vLLM on a T4"] --- B["OpenAI-compatible /v1/completions"]
    B --- C["Python client · generation and scoring"]
    B --- D["Async HTTP streaming"]
    C --> E["Benchmark adapter + SQLite cache"]
    C --> F["Four inference strategies"]
    C --> G["Uncached repeatability check"]
    D --> H["Latency and streaming metrics"]
    E --> I["Benchmark results"]
    I --> J["Custom answer validation"]
    F --> K["1,512 predictions"]
    K --> L["Paired bootstrap and error analysis"]
```

| Component | Engineering decision |
|---|---|
| [Inference client](serve/client.py) | Use raw completions for generation and continuation log probabilities so the prompt text stays under client control. |
| [Benchmark adapter](eval_runner/vllm_model.py) | Connect lm-evaluation-harness to a remote endpoint. Cache requests in [SQLite](eval_runner/cache.py) using the model, endpoint, operation and request inputs. |
| [Experiment runner](improve/infer.py) | Align four strategies by question ID and pace requests at 90 per minute. Store response text or the winning likelihood, prediction and elapsed time. |
| [Streaming profiler](perf/load_test.py) | Time non-empty chunks with asynchronous HTTP requests at concurrency 1, 5 and 10. |
| [Reliability checks](guardrails/README.md) | Bypass the cache for repeated generations and validate saved custom answers against references. |

## Benchmark results

### Full mathematics experiment

All four strategies used the same test split and frozen weights. The likelihood method ranks A–D directly. The other three generate text, then extract a letter. Missing letters count as incorrect.

| Strategy | Correct | Accuracy | No letter extracted | Mean time per question |
|---|---:|---:|---:|---:|
| [Direct generation](improve/results_baseline_gen.json) | 39/378 | 10.3% | 242 | 0.67 s |
| [Letter likelihood](improve/results_baseline_ll.json) | 122/378 | 32.3% | N/A | 2.68 s |
| [Zero-shot CoT](improve/results_cot_0.json) | 138/378 | 36.5% | 79 | 0.93 s |
| [Five-shot CoT](improve/results_cot_5.json) | **193/378** | **51.1%** | **20** | **0.88 s** |

Direct generation had a five-token limit. Letter scoring required four requests per question. Timings include client pacing and the HTTPS tunnel. They describe this run and cannot establish GPU speed or serving cost.

### Separate benchmark runs

| Benchmark | Questions | Accuracy |
|---|---:|---:|
| [HellaSwag](eval_runner/results/hellaswag_20260426_233614.json) | 200 | 42.5% |
| [MMLU High School Biology](eval_runner/results/mmlu_high_school_biology_20260426_234123.json) | 100 | 51.0% |
| [MMLU Elementary Mathematics](eval_runner/results/mmlu_elementary_mathematics_20260426_234541.json) | 100 | 34.0% |
| [Custom short answers](eval_runner/results/mercor_custom_20260426_233810.json) | 15 | 80.0% |

The harness mathematics run uses its own prompt and a 100-question limit. The **32.3%** baseline above comes from the dedicated 378-question experiment.

## Serving performance and reliability

A local client reached a Colab T4 through ngrok. The [load test](perf/metrics.csv) recorded **110 successful requests in 127 attempts**. Short-prompt P95 latency rose from **1,118 ms to 1,223 ms** between concurrency 1 and 10 using the notebook’s interpolated percentiles. Only 10 of 20 long requests succeeded at concurrency 10. All seven prefix-cache and stop-sequence probes failed.

The separate [concurrency test](serve/concurrency_test.py) reported **9.97× request overlap** for ten simultaneous calls. The ratio divides summed request durations by wall time. It cannot identify GPU batch size or cache hits. Three sequential uncached calls with fixed decoding returned **3/3 identical outputs** for one prompt.

## Reproduce the analysis

### Offline · no model server required

From the repository root, use a temporary copy to preserve the committed reports and enriched examples. The analyzer writes `summary.json` and `examples.json` beside its inputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
workdir=$(mktemp -d)
cp -R improve "$workdir/"
python "$workdir/improve/analyze.py"
diff -u improve/summary.json "$workdir/improve/summary.json"
```

The [case study](improve/report.md#verify-the-paired-breakdown) includes a standalone check of the 22/33 breakdown. To explore the load test, install pandas, `matplotlib<3.11` and Jupyter, then open [analysis.ipynb](perf/analysis.ipynb) with `perf/` as the working directory.

### Live · bring a vLLM endpoint

The reference setup used a separate GPU host running `vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 4096`. Supply an accessible base URL supporting `/v1/completions`, streaming and prompt log probabilities. The client requirements cover the local runner. The GPU server is configured separately.

```bash
# From the repository root with the virtual environment active
python -m pip install -r requirements.txt
cp -n .env.example .env
# Set VLLM_URL in .env to the server base URL without /v1
make sample
```

| Command | What it runs |
|---|---|
| `make concurrency` | Ten simultaneous completions |
| `make eval-mmlu` · `make eval-hellaswag` | Biology (100) and HellaSwag (200), respectively |
| `python eval_runner/run_eval.py --task mmlu_elementary_mathematics --limit 100` | Mathematics harness subset |
| `make eval-custom` then `make validate` | Short answers, repeatability and reference checks |
| `make perf` | Streaming workload, overwrites `perf/metrics.csv` |
| `make improve` | Download the split, rerun all strategies and regenerate files in `improve/` |

Run the last two commands in a clean working copy to retain the reference results. The four-strategy comparison covers one subject, one model, one seed and one set of worked examples. See the [experimental limits](improve/report.md#limits-and-next-experiment) before generalizing.

---

EvalForge grew out of a Mercor engineering assessment. The original task identifier `mercor_custom` remains in the runner and saved results for compatibility.
