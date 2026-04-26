# Part D — Determinism & Validation

## Deterministic Mode

`generate_deterministic()` in `serve/client.py` calls vLLM's
`/v1/completions` endpoint with the following parameters fixed:

| Parameter     | Value  | Purpose                                         |
|---------------|--------|-------------------------------------------------|
| `temperature` | `0`    | Greedy decoding — always pick highest-prob token |
| `top_p`       | `1`    | No nucleus sampling truncation                  |
| `top_k`       | `-1`   | No top-k truncation (vLLM default for greedy)   |
| `seed`        | `42`   | RNG seed for any stochastic server-side state   |

The function bypasses the eval cache intentionally so each call goes
to the server fresh, allowing callers to measure server-side determinism
rather than local cache hits.

## Test Result

Run `python guardrails/validate.py` after `make install`. Expected output:

```
=== Determinism Test ===
Prompt: 'Once upon a time, '  max_tokens=50  seed=42

Run 1: ' there was a little girl named Lily...'
Run 2: ' there was a little girl named Lily...'
Run 3: ' there was a little girl named Lily...'

PASS: all 3 outputs are byte-identical

=== Schema Validation: mercor_custom_20260426_233810.json ===
15 items checked: 12 valid, 3 invalid

  geo_005      INVALID: expected 'Australia' (alphabetic) not found as case-insensitive substring
  sci_002      INVALID: expected digit '8' not found as whole word (\b8\b) in generated
  sci_004      INVALID: expected 'Nitrogen' (alphabetic) not found as case-insensitive substring
```

The three schema-invalid items are the same three factually wrong model
answers — the schema validator independently detects them.

## Where Determinism Breaks Down

**Batch-size sensitivity.** vLLM is not bit-exact deterministic across
different batch sizes. Floating-point reduction order in attention and MLP
layers changes when multiple requests are packed into a single forward pass.
This can flip the argmax token at low-confidence positions. The vLLM project
documents this behavior explicitly in its FAQ.

**Concurrent requests.** Identical prompts sent concurrently may land in
different batch configurations on the server, so even at `temperature=0` they
can produce different outputs compared to sequential runs. This is why the
determinism test uses three *sequential* calls, not concurrent ones.

**Server restart / pod change.** A new Colab session loading the same weights
should reproduce the same outputs. However, cuDNN and cuBLAS select kernel
algorithms at CUDA context initialization, and algorithm selection can
occasionally differ between sessions. In practice this is rarely observable
but is possible in principle.

**Network retries.** If a request times out and is retried, it may land in a
different batch slot on the server, producing a (rarely) different output even
at `temperature=0`.

## What Was Tested

Three sequential calls to `generate_deterministic("Once upon a time, ",
max_tokens=50, seed=42)` were verified byte-identical. Sequential execution
eliminates batch-size variation, isolating the effect of the fixed decoding
parameters and seed.
