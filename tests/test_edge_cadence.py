"""Small real-engine guard for boundary membership and calendar grids."""

from temporal_reference.cadence import LOOKBACK, RAW, _features, _utc, _window


def test_release_at_anchor_counted_but_future_and_expired_hidden():
    t = 1_400_000_000
    releases = [(t - LOOKBACK, 1), (t - LOOKBACK + 1, 0), (t, 1), (t + 1, 1)]
    events = _window((t,), releases, [when for when, _ in releases])
    assert events == [
        (t, _utc(t - LOOKBACK + 1), 0.0, "sign"),
        (t, _utc(t), 1.0, "sign"),
    ]


def test_real_engine_changes_only_reference_grid():
    anchors = (1_400_000_000, 1_400_086_400)
    events = [
        (t, _utc(t - hour * 3600), float(hour % 3 == 0), "sign")
        for t in anchors
        for hour in range(0, 192, 7)
    ]
    six = _features(anchors, events, cadence="6h", mode="parity")
    daily = _features(anchors, events, cadence="24h", mode="precomputed")
    assert [r["AlertID"] for r in six] == [r["AlertID"] for r in daily] == list(anchors)
    assert [r[RAW] for r in six] == [28, 28]
    assert [r[RAW] for r in daily] == [7, 7]
    assert (
        [r["observed_base_interval_count"] for r in six]
        == [r["observed_base_interval_count"] for r in daily]
        == [4, 4]
    )
