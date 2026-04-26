"""Download MMLU elementary_mathematics test split and write improve/data.json."""

import json
import os
import sys

from datasets import load_dataset

LETTERS = ["A", "B", "C", "D"]
OUT_PATH = os.path.join(os.path.dirname(__file__), "data.json")


def main():
    print("Loading hails/mmlu_no_train elementary_mathematics test split...")
    ds = load_dataset("hails/mmlu_no_train", "elementary_mathematics", split="test")
    print(f"  {len(ds)} questions found")

    items = []
    for i, row in enumerate(ds):
        correct_idx = int(row["answer"])
        items.append(
            {
                "id": i,
                "question": row["question"],
                "choices": list(row["choices"]),
                "correct_idx": correct_idx,
                "correct_letter": LETTERS[correct_idx],
            }
        )

    with open(OUT_PATH, "w") as f:
        json.dump(items, f, indent=2)

    print(f"Wrote {len(items)} items to {OUT_PATH}")


if __name__ == "__main__":
    main()
