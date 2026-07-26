"""Opt-in clean-checkout smoke for the public feature-materialization journey."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import polars as pl
import pytest

from examples.generate_synthaml_smoke_fixture import write_synthaml_smoke_fixture

pytestmark = pytest.mark.integration


def test_complete_bounded_feature_pipeline(tmp_path: Path) -> None:
    if os.environ.get("RUN_FULL_DEMO_TEST") != "1":
        pytest.skip("set RUN_FULL_DEMO_TEST=1 to execute the bounded full journey")
    root = Path(__file__).parents[1]
    alerts, transactions = write_synthaml_smoke_fixture(tmp_path / "source")
    output = tmp_path / "feature_demo"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(root), environment.get("PYTHONPATH", "")]
    )
    subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "synthaml_end_to_end_feature_pipeline.py"),
            "--alerts",
            str(alerts),
            "--transactions",
            str(transactions),
            "--output-directory",
            str(output),
            "--reported",
            "2",
            "--dismissed",
            "2",
            "--minimum-transaction-count",
            "50",
            "--minimum-pre-detection-transaction-count",
            "10",
            "--minimum-detection-horizon-transaction-count",
            "10",
            "--base-interval",
            "1h",
            "--detection-horizon",
            "1d",
            "--history-window",
            "2d",
            "--historical-evaluation-interval",
            "1h",
            "--sequence-interval",
            "1h",
            "--metric-window",
            "1h",
        ],
        check=True,
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    snapshot = pl.read_parquet(output / "13_final_feature_snapshot_table.parquet")
    integrity = pl.read_parquet(
        output / "14_final_feature_snapshot_integrity.parquet"
    )
    assert snapshot.height == 4
    assert snapshot.width >= 100
    assert integrity["passes_final_snapshot_integrity"].all()
