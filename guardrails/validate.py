"""
guardrails/validate.py

Two things:
  (a) Determinism test — calls generate_deterministic() three times
      sequentially and asserts byte-identical outputs.
  (b) Schema validator — checks every item in the most recent
      mercor_custom results JSON for format/content correctness.

Run:
    python guardrails/validate.py
"""
import sys
import os
import re
import json
import glob
import difflib

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from serve.client import generate_deterministic

# ── (a) Determinism test ──────────────────────────────────────────────────────

_DETERM_PROMPT = "Once upon a time, "
_DETERM_MAX_TOKENS = 50


def test_determinism():
    """Call generate_deterministic three times sequentially; assert identical outputs."""
    print("=== Determinism Test ===")
    print(f"Prompt: {_DETERM_PROMPT!r}  max_tokens={_DETERM_MAX_TOKENS}  seed=42")
    print()

    outputs = []
    for i in range(3):
        out = generate_deterministic(_DETERM_PROMPT, max_tokens=_DETERM_MAX_TOKENS)
        outputs.append(out)
        print(f"Run {i + 1}: {out!r}")

    print()
    all_same = all(o == outputs[0] for o in outputs)

    if all_same:
        print("PASS: all 3 outputs are byte-identical\n")
        return True
    else:
        print("FAIL: outputs differ")
        for i in range(1, len(outputs)):
            if outputs[i] != outputs[0]:
                diff = difflib.unified_diff(
                    outputs[0].splitlines(keepends=True),
                    outputs[i].splitlines(keepends=True),
                    fromfile="run_1",
                    tofile=f"run_{i + 1}",
                )
                print("".join(diff))
        return False


# ── (b) Schema validator ─────────────────────────────────────────────────────

def validate_custom_benchmark_output(item_id: str, expected: str, generated: str) -> dict:
    """
    Validate one benchmark result row for format and content correctness.

    Returns {"valid": bool, "errors": [str]}.

    Checks applied:
    - generated is non-empty after strip
    - generated contains no C0 control characters (except tab/LF/CR)
    - generated length < 1000 chars
    - if expected is digit-only: generated contains expected as a whole word (\b)
    - if expected is purely alphabetic: generated contains expected as a
      case-insensitive substring
    """
    errors = []
    g = generated.strip()

    if not g:
        errors.append("generated is empty after strip")

    # C0 control chars excluding TAB (\x09), LF (\x0a), CR (\x0d)
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", generated):
        errors.append("generated contains control characters")

    if len(generated) >= 1000:
        errors.append(f"generated length {len(generated)} >= 1000 chars")

    e = expected.strip()
    if g and e:
        if re.match(r"^\d+$", e):
            if not re.search(r"\b" + re.escape(e) + r"\b", generated):
                errors.append(
                    f"expected digit {e!r} not found as whole word (\\b{e}\\b) in generated"
                )
        elif e.isalpha():
            if e.lower() not in generated.lower():
                errors.append(
                    f"expected {e!r} (alphabetic) not found as case-insensitive substring"
                )

    return {"valid": len(errors) == 0, "errors": errors}


def _find_latest_results():
    results_dir = os.path.join(_ROOT, "eval_runner", "results")
    candidates = sorted(glob.glob(os.path.join(results_dir, "mercor_custom_*.json")))
    if not candidates:
        raise FileNotFoundError(f"No mercor_custom_*.json in {results_dir}")
    return candidates[-1]


def run_schema_validation():
    """Validate every item in the most recent mercor_custom results file."""
    path = _find_latest_results()
    print(f"=== Schema Validation: {os.path.basename(path)} ===")

    with open(path) as f:
        data = json.load(f)

    items = data.get("results_detail", [])
    n_valid = 0
    n_invalid = 0
    invalid_rows = []

    for item in items:
        result = validate_custom_benchmark_output(
            item_id=item["id"],
            expected=item["expected"],
            generated=item["generated"],
        )
        if result["valid"]:
            n_valid += 1
        else:
            n_invalid += 1
            invalid_rows.append((item["id"], item["expected"], result["errors"]))

    print(f"{len(items)} items checked: {n_valid} valid, {n_invalid} invalid\n")

    if invalid_rows:
        for item_id, expected, errs in invalid_rows:
            for err in errs:
                print(f"  {item_id:<12}  INVALID: {err}")
    else:
        print("  All items passed schema validation.")

    return n_invalid == 0


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    determ_ok = test_determinism()
    schema_ok = run_schema_validation()

    if not determ_ok:
        sys.exit(1)
