# EvalForge · What changed when the model saw five worked examples?

[Project overview](../README.md) · [Summary statistics](../improve/summary.json) · [Question set](../improve/data.json) · [Prompt templates](../improve/optimize_prompt.py)

**Five-shot chain-of-thought scored 193/378, compared with 122/378 for answer-letter likelihood scoring.** The 71-question gain is **+18.8 percentage points** (95% paired bootstrap interval **+12.2 to +25.7**), or **58.2% relative**. The same frozen model produced both results.

Two comparisons answer different questions. The first asks which complete strategy earned more points. The second holds the generation budget and extractor fixed to examine how the zero-shot and five-shot prompts differ.

## Experimental design

Each run used Qwen2.5-0.5B-Instruct on a Colab T4 with vLLM, reached through an ngrok HTTPS tunnel. The [data preparation script](../improve/prepare_data.py) reads the full `elementary_mathematics` test split from `hails/mmlu_no_train`. Each question has four choices and one reference letter.

| Strategy and saved predictions | How it produces an answer | Requests per question | Output limit |
|---|---|---:|---:|
| [Letter likelihood](../improve/results_baseline_ll.json) | Score the continuations ` A` through ` D` and select the largest summed log probability | 4 | 0 tokens |
| [Direct generation](../improve/results_baseline_gen.json) | Complete the same question and choices after `Answer:` | 1 | 5 tokens |
| [Zero-shot CoT](../improve/results_cot_0.json) | Ask the model to think step by step, then generate after `Reasoning:` | 1 | 200 tokens |
| [Five-shot CoT](../improve/results_cot_5.json) | Prepend five solved examples ending in an answer letter, then generate after `Reasoning:` | 1 | 200 tokens |

The custom likelihood path calls [score](../serve/client.py) directly. The separate [100-question harness run](../eval_runner/results/mmlu_elementary_mathematics_20260426_234541.json) scored 34% with another prompt template. Its predictions do not enter these pairs.

The examples cover addition, fractions, percentages, algebra and a word problem. Four of their five answers are C. Example content, letter distribution and formatting may all affect the model’s predictions.

Generation used temperature 0, top-p 1, top-k −1, seed 42 and stop strings `\n\n` and `Question:`. The server context limit was 4,096 tokens. The [extractor](../improve/infer.py) first searches for a letter following “answer is” or “answer:”, then falls back to the last standalone capital A–D. It records `X` if neither rule matches. An extracted letter can still be wrong or incidental.

## Performance on the same 378 questions

![Correct, incorrect and missing-letter counts for all four strategies](../docs/outcomes.svg)

| Strategy | Correct | Accuracy | 95% Wilson interval | Extracted letters | Mean elapsed |
|---|---:|---:|---:|---:|---:|
| Letter likelihood | 122 | 32.3% | 27.76–37.15% | Direct ranking | 2,681 ms |
| Direct generation | 39 | 10.3% | 7.64–13.78% | 136/378 | 670 ms |
| Zero-shot CoT | 138 | 36.5% | 31.81–41.47% | 299/378 | 928 ms |
| Five-shot CoT | 193 | 51.1% | 46.03–56.06% | 358/378 | 882 ms |

Direct generation left **242** answers without a letter. The five-token limit sometimes cut the response off before the model supplied a choice. Comparing that strategy with five-shot CoT changes both the prompt and generation budget. The resulting 40.74-point difference cannot be attributed to the examples alone.

## Paired differences

A correction means the first strategy in a row got a question right that the comparison strategy missed. A regression means the reverse. Differences below use unrounded counts. Intervals and differences are in percentage points.

| Comparison | Corrections | Regressions | Net correct | Difference | 95% paired interval |
|---|---:|---:|---:|---:|---:|
| Five-shot vs letter likelihood | 127 | 56 | **+71** | **+18.78** | +12.17 to +25.66 |
| Five-shot vs zero-shot | 104 | 49 | **+55** | **+14.55** | +8.47 to +20.63 |
| Five-shot vs direct generation | 172 | 18 | **+154** | **+40.74** | +34.92 to +46.83 |
| Letter likelihood vs direct generation | 96 | 13 | **+83** | **+21.96** | +17.20 to +26.72 |

[Analysis code](../improve/analyze.py) aligns records by question ID and resamples the same 378 indices for both strategies in each of 5,000 bootstrap draws (seed 42). The 2.5th and 97.5th percentiles give the interval. Pairing preserves the fact that both conditions faced the same questions.

These intervals describe variation across sampled questions. They exclude variation across prompts, models and seeds. The saved `p_value` field uses twice the fraction of draws crossing zero. A recorded 0 means no such draws occurred. The intervals are the basis for reporting uncertainty here.

## Where the 55 additional points came from

Zero-shot and five-shot CoT share an extractor and a 200-token ceiling. The fraction with a letter rose from **299/378 (79.1%)** to **358/378 (94.7%)**. Grouping by whether each output yielded a letter separates four cases.

| Letter extracted for | Questions | Zero-shot correct | Five-shot correct | Net |
|---|---:|---:|---:|---:|
| Both prompts | 285 | 130 | 152 | **+22** |
| Five-shot only | 73 | 0 | 41 | +41 |
| Zero-shot only | 14 | 8 | 0 | −8 |
| Neither prompt | 6 | 0 | 0 | 0 |
| **All questions** | **378** | **138** | **193** | **+55** |

On the **285 shared cases**, five-shot changed 63 misses into hits and 41 hits into misses. Accuracy rose from **45.6% to 53.3%**. The other **33 net gains** came from the 87 questions with a letter under just one prompt.

This partition is descriptive. A missing letter can hide a correct number, a wrong calculation, an incomplete response or a failed request. Only questions that produced letters under both prompts enter the shared subset, so its accuracy cannot be generalized to the full split.

### Three predictions worth reading

| ID | Question | Zero-shot → five-shot | What changed |
|---|---|---|---|
| 8 | Subtract 16.5 from 142.76 | X → D | Both give 126.26. Only five-shot gives the matching letter. |
| 4 | Four tickets cost $112. Pick the equation and price per ticket. | C → B | Zero-shot mentions $28 but chooses the wrong equation. Five-shot pairs `4t = 112` with $28. |
| 114 | A reader finishes 200 pages in 10 hours. How long for 320 pages? | A → D | Zero-shot gets 20 pages/hour and 16 hours. Five-shot mixes hours and pages, computes 320 hours and selects D (32 hours). |

The [saved example set](../improve/examples.json) uses a different comparison, direct generation versus five-shot. Its first eight corrections are IDs 1, 4, 7, 8, 9, 12, 16 and 17. IDs 97 and 114 illustrate regressions from direct responses of “A”. The saved text alone cannot establish whether those short answers were guesses.

## What the timing measures

Mean elapsed time comes from `latency_ms` in each prediction file. The timer includes the client’s 90-request-per-minute pacing gate, network transit and server work. The likelihood runner scores four continuations sequentially. Each generation strategy makes one request. A complete pass therefore schedules **2,646 calls for 1,512 predictions**, before any retries.

Five-shot averaged 882 ms per question in this run. The 46 ms gap from zero-shot is too small to support a general speed claim from one tunneled run. The [streaming workload](../perf/analysis.ipynb) measures a separate set of prompts. It does not provide GPU utilization or a per-question price.

## Verify the paired breakdown

Run from the repository root with Python 3. This reads the committed prediction files without writing anything or contacting the endpoint.

```python
import json
from pathlib import Path

def read(name):
    path = Path("improve") / f"results_{name}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    indexed = {row["id"]: row for row in rows}
    assert len(indexed) == len(rows) == 378
    return indexed

zero, five = read("cot_0"), read("cot_5")
assert zero.keys() == five.keys()
groups = {}
for key, a in zero.items():
    b = five[key]
    assert a["correct_letter"] == b["correct_letter"]
    flags = (a["predicted_letter"] != "X", b["predicted_letter"] != "X")
    counts = groups.setdefault(flags, [0, 0, 0])
    counts[0] += 1
    counts[1] += a["correct"]
    counts[2] += b["correct"]

for flags, (n, before, after) in sorted(groups.items(), reverse=True):
    print(flags, n, before, after, after - before)
```

To regenerate the statistical summary in a temporary directory, follow the [offline instructions](../README.md#reproduce-the-analysis). The analyzer regenerates a compact example file. The committed examples also include question text and choices.

## Limits and next experiment

One model, one seed, one subject and one set of examples limit the scope of the result. The experiment compares complete inference strategies. It does not measure reasoning in isolation. The runner also catches request errors, so aggregate scores alone cannot distinguish every transport failure from a model failure.

A useful follow-up would hold the token budget, examples and final-answer format constant while varying whether the examples show intermediate reasoning. A separate audit of numeric answers marked `X` would estimate how often the letter-only scorer rejects a correct calculation. Neither experiment is included in the reported results.
