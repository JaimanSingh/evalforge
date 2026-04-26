"""One-shot rescorer for a mercor_custom results JSON.

Usage:
    python eval_runner/rescore_custom.py \
        eval_runner/results/mercor_custom_20260426_232648.json
"""
import sys
import os
import json
import re
import datetime

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _normalize(text):
    text = text.lower().strip().rstrip(".,!?")
    text = re.sub(r" +", " ", text)
    return text


def _is_correct(expected, generated):
    e = _normalize(expected)
    g = _normalize(generated)
    if re.match(r"^\d+$", e):
        return bool(re.search(r"\b" + re.escape(e) + r"\b", g))
    return e in g


def rescore(input_path):
    with open(input_path) as f:
        data = json.load(f)

    updated_detail = []
    for row in data["results_detail"]:
        e_norm = _normalize(row["expected"])
        g_norm = _normalize(row["generated"])
        correct = _is_correct(row["expected"], row["generated"])
        updated_detail.append({
            **row,
            "correct": correct,
            "expected_normalized": e_norm,
            "generated_normalized": g_norm,
        })

    n = len(updated_detail)
    n_correct = sum(r["correct"] for r in updated_detail)
    accuracy = n_correct / n if n > 0 else 0.0

    print(f"Rescored {n} items: {n_correct}/{n} correct — accuracy {accuracy:.4f}")
    for row in updated_detail:
        mark = "✓" if row["correct"] else "✗"
        print(f"  {mark} {row['id']:12s}  exp={row['expected_normalized']!r:20s}  gen={row['generated_normalized'][:60]!r}")

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"mercor_custom_{ts}_rescored.json"
    out_path = os.path.join(os.path.dirname(input_path), out_name)

    out_data = {
        "task": data["task"],
        "n_questions": n,
        "accuracy": accuracy,
        "results_detail": updated_detail,
    }
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)

    print(f"\nWrote {out_path}")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <results_json>")
        sys.exit(1)
    rescore(sys.argv[1])
