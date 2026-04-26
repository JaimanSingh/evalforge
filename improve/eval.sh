#!/bin/bash
set -e
echo "=== Preparing data ==="
python improve/prepare_data.py
echo "=== Running baseline_ll ==="
python improve/infer.py --condition baseline_ll
echo "=== Running baseline_gen ==="
python improve/infer.py --condition baseline_gen
echo "=== Running cot_0 ==="
python improve/infer.py --condition cot_0
echo "=== Running cot_5 ==="
python improve/infer.py --condition cot_5
echo "=== Analyzing ==="
python improve/analyze.py
