"""Part E inference runner.

Usage:
    python improve/infer.py --condition {baseline_ll|baseline_gen|cot_5|cot_0}

Writes improve/results_{condition}.json.
Rate-limited to 90 requests/minute via a simple last-call-time gate.
"""

import argparse
import json
import os
import re
import sys
import time

# Ensure project root is on the path so `serve.client` is importable.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from serve.client import generate_deterministic, score  # noqa: E402
from improve.optimize_prompt import (  # noqa: E402
    build_baseline_prompt,
    build_cot_0shot_prompt,
    build_cot_5shot_prompt,
)

# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------
_MIN_INTERVAL = 60.0 / 90  # 0.6667 s between requests
_last_call_time = 0.0


def _rate_gate():
    global _last_call_time
    elapsed = time.time() - _last_call_time
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)
    _last_call_time = time.time()


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------
_LETTER_RE = re.compile(
    r"(?:answer\s+is|answer\s*:)\s*\(?([A-D])\)?", re.IGNORECASE
)
_STANDALONE_RE = re.compile(r"\b([A-D])\b")


def extract_letter(text):
    m = _LETTER_RE.search(text)
    if m:
        return m.group(1).upper()
    matches = _STANDALONE_RE.findall(text)
    if matches:
        return matches[-1].upper()
    return "X"


# ---------------------------------------------------------------------------
# Per-condition inference
# ---------------------------------------------------------------------------
LETTERS = ["A", "B", "C", "D"]


def run_baseline_ll(item):
    question = item["question"]
    choices = item["choices"]
    prompt = build_baseline_prompt(question, choices)

    best_letter = "X"
    best_lp = None
    t0 = time.time()
    for i, letter in enumerate(LETTERS):
        continuation = f" {letter}"
        try:
            _rate_gate()
            lp, _ = score(prompt, continuation)
        except Exception as e:
            print(f"  [WARN] score error on item {item['id']} option {letter}: {e}")
            lp = float("-inf")
        if best_lp is None or lp > best_lp:
            best_lp = lp
            best_letter = letter

    latency_ms = (time.time() - t0) * 1000
    return {
        "id": item["id"],
        "prompt_used": prompt[:100],
        "generated_text": f"[loglikelihood argmax={best_letter} lp={best_lp:.4f}]",
        "predicted_letter": best_letter,
        "correct_letter": item["correct_letter"],
        "correct": best_letter == item["correct_letter"],
        "latency_ms": round(latency_ms, 1),
    }


def run_generation(item, condition):
    question = item["question"]
    choices = item["choices"]

    if condition == "baseline_gen":
        prompt = build_baseline_prompt(question, choices)
        max_tokens = 5
    elif condition == "cot_0":
        prompt = build_cot_0shot_prompt(question, choices)
        max_tokens = 200
    elif condition == "cot_5":
        prompt = build_cot_5shot_prompt(question, choices)
        max_tokens = 200
    else:
        raise ValueError(f"Unknown condition: {condition}")

    t0 = time.time()
    try:
        _rate_gate()
        text = generate_deterministic(
            prompt,
            max_tokens=max_tokens,
            stop=["\n\n", "Question:"],
        )
    except Exception as e:
        print(f"  [WARN] generate error on item {item['id']}: {e}")
        text = ""

    latency_ms = (time.time() - t0) * 1000
    predicted = extract_letter(text)

    return {
        "id": item["id"],
        "prompt_used": prompt[:100],
        "generated_text": text,
        "predicted_letter": predicted,
        "correct_letter": item["correct_letter"],
        "correct": predicted == item["correct_letter"],
        "latency_ms": round(latency_ms, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        required=True,
        choices=["baseline_ll", "baseline_gen", "cot_0", "cot_5"],
    )
    args = parser.parse_args()
    condition = args.condition

    data_path = os.path.join(_ROOT, "improve", "data.json")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"data.json not found at {data_path} — run prepare_data.py first"
        )

    with open(data_path) as f:
        items = json.load(f)

    print(f"[{condition}] Running on {len(items)} questions (rate limit: 90 req/min)...")
    results = []
    correct_count = 0

    for idx, item in enumerate(items):
        if condition == "baseline_ll":
            result = run_baseline_ll(item)
        else:
            result = run_generation(item, condition)

        results.append(result)
        if result["correct"]:
            correct_count += 1

        if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
            acc = correct_count / (idx + 1) * 100
            print(
                f"  [{condition}] {idx + 1}/{len(items)}  "
                f"running accuracy: {acc:.1f}%"
            )

    out_path = os.path.join(_ROOT, "improve", f"results_{condition}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    final_acc = correct_count / len(items) * 100
    print(
        f"[{condition}] DONE — accuracy: {final_acc:.1f}%  "
        f"({correct_count}/{len(items)})  → {out_path}"
    )


if __name__ == "__main__":
    main()
