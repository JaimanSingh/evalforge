"""Prompt builders for Part E: baseline, 0-shot CoT, and 5-shot CoT."""

EXEMPLARS = [
    {
        "question": "What is 48 + 37?",
        "choices": ["75", "85", "95", "65"],
        "correct": "B",
        "reasoning": (
            "I need to add 48 and 37. Break it up: 48 + 30 = 78, "
            "then 78 + 7 = 85. The answer is B."
        ),
    },
    {
        "question": "What is 3/4 + 1/2?",
        "choices": ["1/2", "4/6", "5/4", "7/8"],
        "correct": "C",
        "reasoning": (
            "To add fractions I need a common denominator. "
            "Convert 1/2 to 2/4. Then 3/4 + 2/4 = 5/4. The answer is C."
        ),
    },
    {
        "question": "What is 20% of 150?",
        "choices": ["20", "25", "30", "35"],
        "correct": "C",
        "reasoning": (
            "20% means 20 per 100, so multiply: 150 × 20 / 100 = 3000 / 100 = 30. "
            "The answer is C."
        ),
    },
    {
        "question": "If 3x = 21, what is x?",
        "choices": ["5", "6", "7", "8"],
        "correct": "C",
        "reasoning": (
            "I need to isolate x. Divide both sides by 3: x = 21 ÷ 3 = 7. "
            "The answer is C."
        ),
    },
    {
        "question": (
            "A store has 5 red pens and 3 blue pens. "
            "How many pens are there in total?"
        ),
        "choices": ["6", "7", "8", "9"],
        "correct": "C",
        "reasoning": (
            "Total = red + blue = 5 + 3 = 8. The answer is C."
        ),
    },
]


def _format_choices(choices):
    letters = ["A", "B", "C", "D"]
    return "  ".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))


def build_baseline_prompt(question, choices):
    return f"Question: {question}\n{_format_choices(choices)}\nAnswer:"


def build_cot_0shot_prompt(question, choices):
    return (
        f"Question: {question}\n"
        f"{_format_choices(choices)}\n"
        "Let's think step by step.\n"
        "Reasoning:"
    )


def build_cot_5shot_prompt(question, choices):
    shots = ""
    for ex in EXEMPLARS:
        shots += (
            f"Question: {ex['question']}\n"
            f"{_format_choices(ex['choices'])}\n"
            f"Reasoning: {ex['reasoning']}\n\n"
        )
    return (
        f"{shots}"
        f"Question: {question}\n"
        f"{_format_choices(choices)}\n"
        "Reasoning:"
    )
