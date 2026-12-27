"""Quick checks for the SNAP transport projection. No live services required."""

import math

import fakeredis
import pytest

pytest.importorskip("psycopg")
from temporal_mle import RedisRealtimeStateStore
from temporal_reference.edges import build_edges
from tools import live_compaction


def test_projection_does_not_use_late_sign_as_a_feature(monkeypatch):
    def project(sign):
        snapshot = build_edges(
            ["1,2,-4,1", f"2,3,{sign},900001", "3,4,6,900001"],
            train_cutoff=900000,
            evaluation_cutoff=900002,
        )
        monkeypatch.setattr(live_compaction, "load_edges", lambda _: snapshot)
        edges, source = live_compaction.read_edges(None, 2)
        store = RedisRealtimeStateStore(fakeredis.FakeRedis(), zone_count=1)
        live_compaction.publish(store, edges)
        observed = store.read_entity_state("2/3")
        assert observed.label_available_timestamp > observed.latest_prediction_timestamp
        assert edges[0][2]["label"] == int(sign < 0)
        return source["input_digest"], edges[0][1], source["negative"]

    pos, neg = project(5), project(-5)
    assert pos[:2] == neg[:2]
    assert (pos[-1], neg[-1]) == (0, 1)


@pytest.mark.parametrize("invalid", [1, 2049])
def test_drill_bound_checked_before_io(invalid):
    with pytest.raises(RuntimeError, match="limit"):
        live_compaction.read_edges(None, invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("score", True),
        ("score", float("nan")),
        ("vector", [1]),
        ("feature_time", "late"),
        ("artifact", "b"),
        ("refer", True),
    ],
)
def test_receipt_must_match_temporal_row_and_approval(field, value):
    from temporal_reference.records import digest

    row = {"case_id": "1/2", "prediction_time": "now", "vector": [0.5]}
    item = {
        "case_id": "1/2",
        "attempt": "monitor:1/2",
        "epoch": 2,
        "artifact": "a",
        "bundle": "bundle",
        "vector": [0.5],
        "feature_time": "now",
        "score": 0.25,
        "refer": False,
    }
    release = {
        "epoch": 2,
        "artifact": "a",
        "version": "2",
        "evidence": {
            "kind": "promotion",
            "bundle": "bundle",
            "policy": {"threshold": 0.5},
        },
    }
    report = {
        "status": "verified",
        "observed_digest": digest([item]),
        "releases": [{}, release],
    }
    edges = [(row, {}, {})]
    assert (
        live_compaction.bind_predictions(edges, [item], report)["served_referrals"] == 0
    )
    bad = dict(item, **{field: value})
    if not (isinstance(value, float) and math.isnan(value)):
        report["observed_digest"] = digest([bad])
    with pytest.raises((ValueError, RuntimeError)):
        live_compaction.bind_predictions(edges, [bad], report)
