"""Property tests for deterministic, bounded history sampling."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from temporal_mle import PolarsTemporalHistorySampler


def _history(*, counts: tuple[int, ...] = (20, 8)) -> pl.LazyFrame:
    anchor = datetime(2025, 1, 10, 12, 0)
    rows: list[dict[str, object]] = []
    for entity_index, count in enumerate(counts, start=1):
        for position in range(count):
            rows.append(
                {
                    "AlertID": entity_index,
                    "Timestamp": anchor - timedelta(hours=count - 1 - position),
                    "event_anchor_timestamp": anchor,
                    "Size": float(position + 1),
                    "Channel": "credit__card",
                    "transaction_id": f"{entity_index}-{position}",
                }
            )
    return pl.DataFrame(rows).lazy()


def test_split_uses_right_closed_detection_boundary() -> None:
    anchor = datetime(2025, 1, 10, 12, 0)
    frame = pl.DataFrame(
        {
            "AlertID": [1, 1, 1],
            "Timestamp": [
                anchor - timedelta(hours=2),
                anchor - timedelta(hours=1),
                anchor,
            ],
            "event_anchor_timestamp": [anchor] * 3,
        }
    ).lazy()
    split = PolarsTemporalHistorySampler.split_history_and_detection(
        frame,
        detection_horizon="1h",
    )
    historical = split["historical"].collect()
    detection = split["detection"].collect()

    assert historical["Timestamp"].to_list() == [
        anchor - timedelta(hours=2),
        anchor - timedelta(hours=1),
    ]
    assert detection["Timestamp"].to_list() == [anchor]


@pytest.mark.parametrize("quota", [1, 2, 5, 20])
def test_evenly_spaced_rows_has_exact_mass_when_support_allows(quota: int) -> None:
    sample = PolarsTemporalHistorySampler.evenly_spaced_rows(
        _history(counts=(20,)), quota=quota
    ).collect()
    assert sample.height == quota
    assert sample["Timestamp"].is_sorted()
    assert sample["Timestamp"].n_unique() == quota


def test_evenly_spaced_rows_returns_all_rows_when_quota_exceeds_support() -> None:
    source = _history(counts=(4,)).collect()
    sample = PolarsTemporalHistorySampler.evenly_spaced_rows(
        source.lazy(), quota=10
    ).collect()
    assert sample.equals(source)


def test_evenly_spaced_rows_preserves_first_and_last_for_quota_at_least_two() -> None:
    source = _history(counts=(20,)).collect()
    sample = PolarsTemporalHistorySampler.evenly_spaced_rows(
        source.lazy(), quota=6
    ).collect()
    assert sample["Timestamp"].min() == source["Timestamp"].min()
    assert sample["Timestamp"].max() == source["Timestamp"].max()


def test_evenly_spaced_rows_operates_independently_per_entity() -> None:
    sample = PolarsTemporalHistorySampler.evenly_spaced_rows(
        _history(), quota=5
    ).collect()
    counts = sample.group_by("AlertID").len().sort("AlertID")
    assert counts["len"].to_list() == [5, 5]


def test_recent_tail_keeps_latest_rows_in_ascending_output_order() -> None:
    source = _history(counts=(10,)).collect()
    sample = PolarsTemporalHistorySampler.trim_per_entity(
        source.lazy(),
        maximum_rows_per_entity=3,
        strategy="recent_tail",
    ).collect()
    expected = source.sort("Timestamp").tail(3)
    assert sample.equals(expected)


def test_deterministic_hash_is_reproducible_and_seed_sensitive() -> None:
    frame = _history(counts=(40,))
    one = PolarsTemporalHistorySampler.trim_per_entity(
        frame,
        maximum_rows_per_entity=8,
        strategy="deterministic_hash",
        identity_columns=("transaction_id",),
        random_seed=42,
    ).collect()
    two = PolarsTemporalHistorySampler.trim_per_entity(
        frame,
        maximum_rows_per_entity=8,
        strategy="deterministic_hash",
        identity_columns=("transaction_id",),
        random_seed=42,
    ).collect()
    three = PolarsTemporalHistorySampler.trim_per_entity(
        frame,
        maximum_rows_per_entity=8,
        strategy="deterministic_hash",
        identity_columns=("transaction_id",),
        random_seed=7,
    ).collect()
    assert one.equals(two)
    assert one["transaction_id"].to_list() != three["transaction_id"].to_list()


def test_minimum_support_excludes_under_supported_entities() -> None:
    sample = PolarsTemporalHistorySampler.trim_per_entity(
        _history(counts=(20, 3)),
        maximum_rows_per_entity=5,
        minimum_rows_per_entity=4,
    ).collect()
    assert sample["AlertID"].unique().to_list() == [1]
    assert sample.height == 5


def test_phase_balanced_sample_has_exact_requested_masses() -> None:
    anchor = datetime(2025, 1, 10, 12, 0)
    rows = []
    for entity in (1, 2):
        for hour in range(31):
            rows.append(
                {
                    "AlertID": entity,
                    "Timestamp": anchor - timedelta(hours=30 - hour),
                    "event_anchor_timestamp": anchor,
                }
            )
    frame = pl.DataFrame(rows).lazy()
    result = PolarsTemporalHistorySampler.phase_balanced_inspection_sample(
        frame,
        detection_horizon="10h",
        historical_rows_per_entity=4,
        detection_rows_per_entity=6,
    )
    historical = result["historical_sample"].collect()
    detection = result["detection_sample"].collect()
    combined = result["combined_sample"].collect()

    assert historical.height == 8
    assert detection.height == 12
    assert combined.height == 20
    phase_counts = combined.group_by("sample_phase").len().sort("sample_phase")
    assert dict(
        zip(phase_counts["sample_phase"], phase_counts["len"], strict=True)
    ) == {
        "detection": 12,
        "historical": 8,
    }


def test_integrity_report_proves_containment_mass_uniqueness_and_boundaries() -> None:
    source = _history(counts=(20, 8))
    sample = PolarsTemporalHistorySampler.evenly_spaced_rows(source, quota=5)
    report = PolarsTemporalHistorySampler.inspection_sample_integrity(source, sample)
    assert report["sample_row_count"].to_list() == [5, 5]
    for column in (
        "sample_mass_within_source",
        "sample_timestamps_unique",
        "sample_is_contained_in_source",
        "first_boundary_preserved",
        "last_boundary_preserved",
    ):
        assert report[column].all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"quota": 0}, "quota must be positive"),
    ],
)
def test_invalid_even_spacing_arguments_are_rejected(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        PolarsTemporalHistorySampler.evenly_spaced_rows(_history(), **kwargs)


def test_invalid_trim_configuration_and_strategy_are_rejected() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        PolarsTemporalHistorySampler.trim_per_entity(
            _history(),
            maximum_rows_per_entity=3,
            minimum_rows_per_entity=4,
        )
    with pytest.raises(ValueError, match="unsupported history sampling strategy"):
        PolarsTemporalHistorySampler.trim_per_entity(
            _history(),
            maximum_rows_per_entity=3,
            strategy="not-a-policy",  # type: ignore[arg-type]
        )
