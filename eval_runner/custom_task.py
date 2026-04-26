import sys
import os
import json
import re

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_ROOT_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve.client import generate as _generate, VLLM_MODEL, VLLM_URL
from cache import Cache

_BENCHMARK = os.path.join(_THIS_DIR, "custom_benchmark.json")
_cache = Cache()


def _normalize(text):
    text = text.lower().strip().rstrip(".,!?")
    text = re.sub(r" +", " ", text)
    return text


def _is_correct(expected, generated):
    """Substring match after normalization; word-boundary match for pure digits."""
    e = _normalize(expected)
    g = _normalize(generated)
    if re.match(r"^\d+$", e):
        return bool(re.search(r"\b" + re.escape(e) + r"\b", g))
    return e in g


def _load_items(limit=None):
    with open(_BENCHMARK) as f:
        data = json.load(f)
    items = data["items"]
    if limit is not None:
        items = items[:limit]
    return items


def run_custom_eval(limit=None):
    """Generate answers for each benchmark item and score by exact match.

    Returns a dict: {task, n_questions, accuracy, results_detail}
    """
    items = _load_items(limit)
    detail = []

    for item in items:
        cached = _cache.get(
            model=VLLM_MODEL, url=VLLM_URL,
            task="generate", ctx=item["prompt"],
            until=["\n"], max_tokens=32,
        )
        if cached is not None:
            generated = cached
        else:
            generated = _generate(
                item["prompt"], max_tokens=32, temperature=0,
                stop=["\n"], stream=False,
            )
            _cache.put(generated,
                       model=VLLM_MODEL, url=VLLM_URL,
                       task="generate", ctx=item["prompt"],
                       until=["\n"], max_tokens=32)

        correct = _is_correct(item["expected"], generated)
        detail.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "expected": item["expected"],
            "generated": generated,
            "correct": correct,
            "expected_normalized": _normalize(item["expected"]),
            "generated_normalized": _normalize(generated),
        })

    n = len(items)
    n_correct = sum(d["correct"] for d in detail)
    accuracy = n_correct / n if n > 0 else 0.0

    return {
        "task": "mercor_custom",
        "n_questions": n,
        "accuracy": accuracy,
        "results_detail": detail,
    }
