.PHONY: install sample concurrency eval-mmlu eval-hellaswag eval-custom eval-all eval-mmlu-math perf validate improve
install:
	pip install -r requirements.txt

sample:
	python serve/sample.py

concurrency:
	python serve/concurrency_test.py

eval-mmlu:
	python eval_runner/run_eval.py --task mmlu_high_school_biology --limit 100

eval-hellaswag:
	python eval_runner/run_eval.py --task hellaswag --limit 200

eval-custom:
	python eval_runner/run_eval.py --task mercor_custom

eval-all:
	python eval_runner/run_eval.py --task all --limit 100

perf:
	python perf/load_test.py

validate:
	python guardrails/validate.py

improve:
	bash improve/eval.sh
