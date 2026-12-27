"""Run bounded Repository-1 gates in an explicit, dependency-aware order."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

FAST_TESTS = (
    "tests/test_data_layer_contract.py",
    "tests/test_data_integrity.py",
    "tests/test_kernel_parity.py",
    "tests/test_detection_trajectory_review_contract.py",
    "tests/test_feature_integrity_properties.py",
    "tests/test_temporal_history_sampler.py",
    "tests/test_scientific_sequence_feature_engine.py",
    "tests/test_feast_release_config.py",
    "tests/test_demo_pipeline_policy.py",
    "tests/test_mlflow_split_policy.py",
)
SLOW_TESTS = ("tests/test_historical_periodicity_weighting.py",)
SDK_TESTS = (
    "tests/test_feast_offline_online_parity.py",
    "tests/test_mlflow_registry_integration.py",
    "tests/test_bentoml_release_integration.py",
    "tests/test_evidently_delayed_monitoring.py",
)


def run(command: list[str], *, environment: dict[str, str] | None = None) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=("fast", "feature", "sdk", "all"),
        default="fast",
    )
    parser.add_argument("--full-demo", action="store_true")
    args = parser.parse_args()
    python = sys.executable

    run([python, "tools/verify_clean_checkout.py"])
    run([python, "tools/repository_static_audit.py"])
    if args.profile in {"fast", "feature", "all"}:
        for test in FAST_TESTS:
            run([python, "-m", "pytest", test, "-vv", "-rs"])
    if args.profile in {"feature", "all"}:
        for test in SLOW_TESTS:
            run([python, "-m", "pytest", test, "-vv", "-rs", "--durations=0"])
    if args.profile in {"sdk", "all"}:
        run([python, "tools/verify_demo_environment.py", "--profile", "sdk"])
        for test in SDK_TESTS:
            run([python, "-m", "pytest", test, "-vv", "-rs"])
    if args.full_demo:
        environment = dict(os.environ)
        environment["RUN_FULL_DEMO_TEST"] = "1"
        run(
            [
                python,
                "-m",
                "pytest",
                "tests/test_full_feature_pipeline_smoke.py",
                "-vv",
                "-rs",
            ],
            environment=environment,
        )


if __name__ == "__main__":
    main()
