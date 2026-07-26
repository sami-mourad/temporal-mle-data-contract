.PHONY: setup doctor audit test-fast test-feature test-sdk test-all trace-scientific configure-feast verify-feast

setup:
	poetry sync --all-extras

doctor:
	poetry run python tools/verify_demo_environment.py --profile all

audit:
	poetry run python tools/verify_clean_checkout.py
	poetry run python tools/repository_static_audit.py

test-fast:
	poetry run python tools/run_review_gates.py --profile fast

test-feature:
	poetry run python tools/run_review_gates.py --profile feature

test-sdk:
	poetry run python tools/run_review_gates.py --profile sdk

test-all:
	poetry run python tools/run_review_gates.py --profile all --full-demo

trace-scientific:
	poetry run python examples/scientific_sequence_calculation_trace.py \
		--output-directory data/review/scientific_sequence_trace

configure-feast:
	poetry run python tools/configure_feast_release.py \
		--feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
		--release-id demo-v1

verify-feast:
	poetry run python tools/verify_feast_release.py
