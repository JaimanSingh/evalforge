"""Part E analysis: accuracy, confidence intervals, bootstrap diffs, examples.

Writes improve/summary.json and improve/examples.json, then prints a table.
"""

import json
import math
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_IMPROVE = os.path.join(_ROOT, "improve")

CONDITIONS = ["baseline_ll", "baseline_gen", "cot_0", "cot_5"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_ci(n, k, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - margin, center + margin


def bootstrap_diff(correct1, correct2, n_resamples=5000, seed=42):
    """Paired bootstrap CI and p-value for accuracy(1) - accuracy(2).

    correct1, correct2: lists of bool, same length, paired by question id.
    Returns (observed_diff, ci_low, ci_high, p_value).
    p_value: two-sided fraction of resamples where sign flips.
    """
    rng = np.random.default_rng(seed)
    a1 = np.array(correct1, dtype=float)
    a2 = np.array(correct2, dtype=float)
    n = len(a1)
    observed_diff = a1.mean() - a2.mean()

    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = a1[idx].mean() - a2[idx].mean()

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))

    if observed_diff >= 0:
        p_value = float(np.mean(diffs <= 0)) * 2
    else:
        p_value = float(np.mean(diffs >= 0)) * 2
    p_value = min(p_value, 1.0)

    return float(observed_diff), ci_low, ci_high, p_value


# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------

def load_results(condition):
    path = os.path.join(_IMPROVE, f"results_{condition}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing results file: {path}")
    with open(path) as f:
        return {r["id"]: r for r in json.load(f)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data = {}
    for cond in CONDITIONS:
        data[cond] = load_results(cond)

    # Align all conditions on shared question ids
    all_ids = sorted(
        set.intersection(*[set(data[c].keys()) for c in CONDITIONS])
    )
    n = len(all_ids)
    print(f"Aligned {n} questions across all conditions\n")

    def correctness(cond):
        return [bool(data[cond][qid]["correct"]) for qid in all_ids]

    # --- Per-condition accuracy + Wilson CI ---
    stats = {}
    for cond in CONDITIONS:
        c_arr = correctness(cond)
        k = sum(c_arr)
        lo, hi = wilson_ci(n, k)
        stats[cond] = {
            "n": n,
            "correct": k,
            "accuracy": round(k / n, 4),
            "wilson_ci_95": [round(lo, 4), round(hi, 4)],
        }

    # --- Pairwise bootstrap comparisons ---
    comparisons = {}

    def compare(c1, c2, label):
        arr1 = correctness(c1)
        arr2 = correctness(c2)
        diff, ci_lo, ci_hi, pval = bootstrap_diff(arr1, arr2)
        comparisons[label] = {
            "condition_1": c1,
            "condition_2": c2,
            "acc_1": stats[c1]["accuracy"],
            "acc_2": stats[c2]["accuracy"],
            "observed_diff": round(diff, 4),
            "bootstrap_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "p_value": round(pval, 4),
            "n_resamples": 5000,
        }

    compare("cot_5", "baseline_gen", "cot_5_vs_baseline_gen")
    compare("cot_5", "cot_0", "cot_5_vs_cot_0")
    compare("baseline_ll", "baseline_gen", "baseline_ll_vs_baseline_gen")
    compare("cot_5", "baseline_ll", "cot_5_vs_baseline_ll")

    # --- Mine examples ---
    cot5 = data["cot_5"]
    bgen = data["baseline_gen"]

    cot_helped = [
        qid for qid in all_ids
        if cot5[qid]["correct"] and not bgen[qid]["correct"]
    ]
    cot_hurt = [
        qid for qid in all_ids
        if not cot5[qid]["correct"] and bgen[qid]["correct"]
    ]
    both_wrong = [
        qid for qid in all_ids
        if not cot5[qid]["correct"] and not bgen[qid]["correct"]
    ]

    def make_example(qid, tag):
        return {
            "id": qid,
            "tag": tag,
            "correct_letter": cot5[qid]["correct_letter"],
            "baseline_gen_predicted": bgen[qid]["predicted_letter"],
            "baseline_gen_text": bgen[qid]["generated_text"],
            "cot5_predicted": cot5[qid]["predicted_letter"],
            "cot5_text": cot5[qid]["generated_text"],
        }

    examples = []
    for qid in cot_helped[:8]:
        examples.append(make_example(qid, "cot_helped"))

    hurt_needed = 4
    for qid in cot_hurt[:hurt_needed]:
        examples.append(make_example(qid, "cot_hurt"))
    if len(cot_hurt) < hurt_needed:
        for qid in both_wrong[: hurt_needed - len(cot_hurt)]:
            examples.append(make_example(qid, "both_wrong"))

    # --- Write outputs ---
    summary = {"per_condition": stats, "comparisons": comparisons}
    with open(os.path.join(_IMPROVE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Wrote improve/summary.json")

    with open(os.path.join(_IMPROVE, "examples.json"), "w") as f:
        json.dump(examples, f, indent=2)
    print("Wrote improve/examples.json")

    # --- Print table ---
    print("\n=== Per-condition accuracy (95% Wilson CI) ===")
    print(f"{'Condition':<16} {'Acc':>6}  {'CI low':>8}  {'CI high':>8}  {'k/n':>10}")
    print("-" * 55)
    for cond in CONDITIONS:
        s = stats[cond]
        lo, hi = s["wilson_ci_95"]
        print(
            f"{cond:<16} {s['accuracy']:>6.3f}  {lo:>8.3f}  {hi:>8.3f}  "
            f"{s['correct']:>4}/{s['n']}"
        )

    print("\n=== Pairwise comparisons (bootstrap, 5000 resamples) ===")
    print(
        f"{'Comparison':<32} {'Diff':>7}  {'CI':>18}  {'p-val':>7}"
    )
    print("-" * 70)
    for label, c in comparisons.items():
        ci_str = f"[{c['bootstrap_ci_95'][0]:+.3f}, {c['bootstrap_ci_95'][1]:+.3f}]"
        print(
            f"{label:<32} {c['observed_diff']:>+7.3f}  {ci_str:>18}  "
            f"{c['p_value']:>7.4f}"
        )

    print(f"\nMined {len(examples)} examples → improve/examples.json")
    print(
        f"  CoT helped: {len(cot_helped)}  |  "
        f"CoT hurt: {len(cot_hurt)}  |  "
        f"Both wrong: {len(both_wrong)}"
    )


if __name__ == "__main__":
    main()
