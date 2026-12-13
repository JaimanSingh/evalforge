# Repeatability and answer validation

[EvalForge](../README.md) checks two different failure modes. The first check asks whether a live endpoint returns identical text on repeated calls. The second asks whether a saved response contains the expected answer in a usable format.

## Same responses, different scores

The custom benchmark includes 15 short questions. Every saved response in the [original run](../eval_runner/results/mercor_custom_20260426_232648.json) matches its counterpart in the [rescored run](../eval_runner/results/mercor_custom_20260426_233739_rescored.json) byte for byte. The recorded score changed from **0/15 to 12/15 (80%)**.

For example, the reference for `arith_001` is `12`. The model wrote “The answer to 7 + 5 is 12.” The original record marked it incorrect. The [rescorer](../eval_runner/rescore_custom.py) accepts 12 as a whole number inside the sentence.

The [custom task](../eval_runner/custom_task.py) normalizes case, whitespace and trailing punctuation, then checks text inclusion or whole-word digit matching. This allows a full sentence to earn credit. It can also accept a sentence that mentions and rejects the reference. Review ambiguous matches individually.

### Validation of the latest saved run

[validate.py](validate.py) selects the last matching `mercor_custom_*.json` filename in lexical order under `eval_runner/results/`. For the [committed run](../eval_runner/results/mercor_custom_20260426_233810.json) it accepts 12 rows and flags three.

| Question ID | Reference | What the response claims |
|---|---|---|
| `geo_005` | Australia | Antarctica is the smallest continent. |
| `sci_002` | 8 | Earth is the only planet. |
| `sci_004` | Nitrogen | Carbon dioxide accounts for about 78% of the atmosphere. |

The validator rejects blank responses, disallowed control characters and strings of 1,000 or more characters. It looks for digit-only references as whole words and alphabetic references as case-insensitive substrings. Other reference formats receive only the structural checks. The validator uses the known reference, so it cannot independently verify factual claims.

## Repeatability at the endpoint

The [client](../serve/client.py) bypasses the SQLite evaluation cache for `generate_deterministic()`. The recorded test sent `"Once upon a time, "` three times sequentially with a 50-token limit, temperature 0, top-p 1, top-k −1 and seed 42. All **3/3** returned strings matched exactly.

This tests one prompt on a single live setup. Concurrent scheduling, a restarted GPU host or a different software stack may yield different outputs. The check does not exercise those conditions.

## Run the checks

Configure the [live endpoint](../README.md#reproduce-the-analysis) and run from the repository root.

```bash
make eval-custom
make validate
```

The custom evaluation can reuse cached responses. The repeatability check always makes fresh requests. Inspect the printed invalid rows even if the process succeeds. The script exits with status 1 on a repeatability mismatch, while reference mismatches alone do not change the exit status.
