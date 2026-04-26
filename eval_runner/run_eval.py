import sys
import os
import argparse
import json
import datetime

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_ROOT_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Import side-effectful modules that register the model and task
import vllm_model   # registers @register_model("vllm-remote")
import custom_task  # provides run_custom_eval()

import lm_eval

RESULTS_DIR = os.path.join(_THIS_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

LM_EVAL_TASKS = {
    "mmlu_high_school_biology",
    "mmlu_elementary_mathematics",
    "hellaswag",
}

ALL_TASKS = [
    "mmlu_high_school_biology",
    "mmlu_elementary_mathematics",
    "hellaswag",
    "mercor_custom",
]


def _run_lm_eval_task(task_name, limit):
    print(f"\n=== Running {task_name} (limit={limit}) ===")
    results = lm_eval.simple_evaluate(
        model="vllm-remote",
        tasks=[task_name],
        limit=limit,
        log_samples=False,
    )
    task_results = results["results"][task_name]
    # acc key may be "acc,none" (0.4.x) or "acc" (older)
    acc_key = next((k for k in task_results if k.startswith("acc") and "stderr" not in k), None)
    accuracy = task_results.get(acc_key, 0.0) if acc_key else 0.0
    return {
        "task": task_name,
        "n_questions": limit,
        "accuracy": accuracy,
        "raw": results,
    }


def _run_task(task_name, limit):
    if task_name == "mercor_custom":
        print(f"\n=== Running mercor_custom (all {limit or 15} items) ===")
        return custom_task.run_custom_eval(limit=limit)
    return _run_lm_eval_task(task_name, limit)


def _write_results(task_name, data):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULTS_DIR, f"{task_name}_{ts}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Results written to {path}")
    return path


def _print_summary(rows):
    header = f"{'Task':<35} {'Questions':>9} {'Accuracy':>9}"
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in rows:
        print(f"{r['task']:<35} {r['n_questions']:>9} {r['accuracy']:>9.4f}")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Run LLM evaluations via vllm-remote")
    parser.add_argument("--task", required=True,
                        help="Task name or 'all'")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max questions per task (default: task default)")
    args = parser.parse_args()

    tasks = ALL_TASKS if args.task == "all" else [args.task]

    summary_rows = []
    for task_name in tasks:
        limit = args.limit
        # Apply sensible defaults when running 'all' without explicit limit
        if limit is None:
            if task_name == "mercor_custom":
                limit = None  # run all 15
            elif task_name == "hellaswag":
                limit = 200
            else:
                limit = 100

        data = _run_task(task_name, limit)
        _write_results(task_name, data)
        summary_rows.append({
            "task": data["task"],
            "n_questions": data["n_questions"],
            "accuracy": data["accuracy"],
        })

    _print_summary(summary_rows)


if __name__ == "__main__":
    main()
