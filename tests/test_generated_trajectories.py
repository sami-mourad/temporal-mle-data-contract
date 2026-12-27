"""Generated adversarial histories with an independent raw-event oracle."""

from collections import defaultdict
from datetime import datetime, timedelta
from random import Random
from statistics import fmean, stdev

import polars as pl
import pytest

from temporal_mle import PolarsDetectionTrajectoryFeatureEngine as Engine
from temporal_mle import PolarsTrajectoryFeatureIntegrityAuditor as Audit


def test_generated_grid_interior_ties_boundaries_and_future_exclusion():
    # One case per seed, 48 different exact anchors, eighths avoid input rounding.
    records = []
    anchors = []
    expected = defaultdict(list)
    for seed in range(48):
        rng = Random(seed)
        anchor = datetime(2020, 2, 29, 0, 3, 17, rng.randint(1, 999999))
        anchors.append((seed, anchor))
        for channel in ("a", "b"):
            ages = [-1, 0, 0, 1, 299999999, 300000000, 300000001, 599999999, 600000000]
            ages.extend(
                rng.randrange(-5000, 1200000000) for _ in range(rng.randint(4, 36))
            )
            for age in ages:
                moment = anchor - timedelta(microseconds=age)
                value = rng.randint(-500, 500) / 8
                records.append((seed, channel, moment, value, anchor))
                for k in range(4):
                    end = anchor - timedelta(minutes=5 * k)
                    if end - timedelta(minutes=5) < moment <= end:
                        expected[seed, channel, end].append(value)
    Random(49).shuffle(records)
    frame = pl.DataFrame(
        records,
        schema=["AlertID", "Channel", "Timestamp", "Size", "anchor"],
        orient="row",
    )
    tx = frame.drop("anchor").lazy()
    eligible = (
        frame.filter(pl.col("Timestamp") <= pl.col("anchor")).drop("anchor").lazy()
    )
    cuts = pl.DataFrame(
        anchors, schema=["AlertID", "event_anchor_timestamp"], orient="row"
    ).lazy()
    engine = Engine(tx, cuts)
    bins = engine.bin_table().collect()
    audit = Audit.bin_mass_reconciliation(eligible, bins.lazy())
    assert audit.height == 96 and audit["passes_mass_conservation"].all()
    assert not Audit.bin_mass_reconciliation(tx, bins.lazy())[
        "passes_mass_conservation"
    ].any()
    # Full-join nulls may not be silently dropped by a reduction.
    dropped = Audit.bin_mass_reconciliation(
        eligible, bins.lazy().filter(pl.col("Channel") == "a")
    )
    assert not dropped["passes_mass_conservation"].all()
    assert not dropped["passes_mass_conservation"].null_count()
    actual = {}
    for row in bins.iter_rows(named=True):
        key = (row["AlertID"], row["Channel"], row["state_timestamp"])
        assert key not in actual
        actual[key] = row["base_interval_transaction_count"]
    assert actual == {k: len(v) for k, v in expected.items()}
    states = engine.detection_states(
        metric_windows=("5m",), detection_horizon="20m"
    ).collect()
    assert states.height == 384
    for row in states.iter_rows(named=True):
        values = expected[(row["AlertID"], row["Channel"], row["state_timestamp"])]
        assert row["transaction_count"] == len(values)
        assert row["transaction_amount_flow"] == pytest.approx(sum(values))
        if values:
            assert row["transaction_amount_mean"] == pytest.approx(fmean(values))
        else:
            assert row["transaction_amount_mean"] is None
        if len(values) > 1:
            assert row["transaction_amount_standard_deviation"] == pytest.approx(
                stdev(values)
            )
        else:
            assert row["transaction_amount_standard_deviation"] is None


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([], "no_support"),
        ([0.0], "no_support"),
        ([1.0], "zero_dispersion"),
        ([1.0, 1.0], "variable"),
    ],
)
def test_no_support_is_different_from_constant_history(weights, expected):
    observations = [2.0, 4.0][: len(weights)]
    diagnostic = pl.DataFrame(
        {
            "effective_observation_weight": weights,
            "weighted_metric_contribution": [
                w * x for w, x in zip(weights, observations, strict=True)
            ],
            "weighted_metric_squared_contribution": [
                w * x * x for w, x in zip(weights, observations, strict=True)
            ],
        },
        schema={
            k: pl.Float64
            for k in (
                "effective_observation_weight",
                "weighted_metric_contribution",
                "weighted_metric_squared_contribution",
            )
        },
    )
    table = pl.DataFrame(
        {
            "n": [4.0],
            "historical_reference__1h__weighted_mean__n": [None],
            "historical_reference__1h__weighted_standard_deviation__n": [None],
            "standardized_deviation__1h__n": [None],
        }
    )
    row = Audit.historical_moment_reconstruction(
        diagnostic, table, history_token="1h", metric="n"
    ).row(0, named=True)
    assert row["reference_state"] == expected
    assert row["manual_standardized_deviation"] == (
        1.0 if expected == "variable" else None
    )
