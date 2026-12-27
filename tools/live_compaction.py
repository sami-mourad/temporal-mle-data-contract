"""Opt-in local PostgreSQL and Redis fault drill with SNAP signed edges."""

import argparse
import json
import math
import os
import secrets
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from multiprocessing import get_context
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import psycopg
import redis
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError

from temporal_mle import (
    HistoricalPostgreSQLRepository,
    NightlyHistoricalBatchCoordinator,
    RedisRealtimeStateStore,
)
from temporal_reference.edges import load_edges
from temporal_reference.records import digest

ZONE = "zone-00"
DELAY = timedelta(days=1)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def docker(*args, **kwargs):
    return subprocess.check_output(
        ["docker", "--host", "unix:///var/run/docker.sock", *args],
        text=True,
        timeout=45,
        **kwargs,
    ).strip()


@contextmanager
def disposable(image, port, *args, env=None):
    container = docker(
        "run",
        "--rm",
        "--pull=never",
        *(
            ["--label", "lifelong.cycle=" + os.environ["LIFELONG_CYCLE"]]
            if os.environ.get("LIFELONG_CYCLE")
            else []
        ),
        "-d",
        "--name",
        "temporal-drill-" + secrets.token_hex(8),
        "-p",
        f"127.0.0.1::{port}",
        *args,
        image,
        env=env,
    )
    try:
        ip, mapped = docker("port", container, f"{port}/tcp").split(":")
        check(ip == "127.0.0.1", "nonlocal port mapping")
        yield int(mapped)
    finally:
        docker("stop", "-t", "2", container)


def read_edges(path, limit):
    check(2 <= limit <= 2048, "limit must be between 2 and 2048")
    snapshot = load_edges(path)
    rows = snapshot["evaluation"][:limit]
    check(len(rows) == limit, "incomplete evaluation slice")
    delayed = {row["case_id"]: row for row in snapshot["outcomes"]}
    # Complete the label stream after prediction, including later arrivals.
    edges = [
        (
            row,
            dict(zip(snapshot["feature_names"], row["vector"], strict=True)),
            row if row["label"] is not None else delayed[row["case_id"]],
        )
        for row in rows
    ]
    return edges, {
        "pairs": limit,
        "negative": sum(label["label"] for _, _, label in edges),
        "protocol": snapshot["protocol"],
        "input_digest": snapshot["input_digest"],
    }


def bind_predictions(edges, observations, report):
    """Map the verified monitor cohort to the transport without importing Lifelong."""
    check(
        report["status"] == "verified"
        and digest(observations) == report["observed_digest"],
        "unverified receipts",
    )
    release = report["releases"][1]
    check(
        release["epoch"] == 2 and release["evidence"]["kind"] == "promotion",
        "unexpected release",
    )
    by_id = {r["case_id"]: r for r in observations if r["epoch"] == 2}
    check(
        len(by_id) == len(edges) == sum(r["epoch"] == 2 for r in observations),
        "incomplete or duplicate cohort",
    )
    threshold = release["evidence"]["policy"]["threshold"]
    check(type(threshold) in (int, float) and 0 <= threshold <= 1, "invalid threshold")
    for row, _, _ in edges:
        key = row["case_id"]
        item = by_id.get(key)
        check(
            item is not None
            and item["attempt"] == "monitor:" + key
            and item["artifact"] == release["artifact"]
            and item["bundle"] == release["evidence"]["bundle"]
            and item["feature_time"] == row["prediction_time"]
            and digest(item["vector"]) == digest(row["vector"]),
            "wrong historical receipt",
        )
        score = item["score"]
        check(
            type(score) in (int, float)
            and math.isfinite(score)
            and 0 <= score <= 1
            and item["refer"] is (score >= threshold),
            "invalid score or action",
        )
        row["served"] = {
            "score": score,
            "version": str(release["version"]),
            "threshold": threshold,
        }
    return {
        "model_sha256": release["artifact"],
        "observed_digest": report["observed_digest"],
        "served_referrals": sum(v["refer"] for v in by_id.values()),
    }


def publish(store, edges):
    """Use verified SDK scores when supplied, otherwise the diagnostic prior."""
    for row, attributes, outcome in edges:
        key = row["case_id"]
        at = datetime.fromisoformat(row["prediction_time"])
        served = row.get("served", {})
        score = served.get("score", attributes["global_negative_rate"])
        threshold = served.get("threshold", 0.5)
        common = {
            "entity_id": key,
            "evaluation_timestamp": at,
            "sample_id": key,
            "feature_schema_version": "signed-edge-v1",
        }
        feature = dict(
            **common,
            feature_service_name="sign",
            features=attributes,
        )
        prediction = dict(
            **common,
            prediction_id=key,
            prediction_timestamp=at,
            model_name="edge_sign_replay" if served else "smoothed-prior",
            model_version=served.get("version", "1"),
            fraud_probability=score,
            decision_threshold=threshold,
            predicted_positive=score >= threshold,
        )
        store.write_feature_snapshot(feature)
        store.write_prediction_event(prediction)
        store.append_transaction_events(
            [
                {
                    "entity_id": key,
                    "transaction_id": key,
                    "transaction_timestamp": at,
                    "transaction_amount": 1.0,
                    "channel": "signed-edge",
                }
            ]
        )
        store.append_label_events(
            [
                {
                    "entity_id": key,
                    "label_value": "Reported" if outcome["label"] else "Dismissed",
                    "label_available_timestamp": outcome["label_time"],
                    "label_source": "snap-sign",
                    "label_availability_policy_version": "edge-delay-v1",
                }
            ]
        )
    return feature, prediction


def stale_probe(store, feature, prediction):
    """Use a second namespace so this fault does not change cohort support."""
    store.write_feature_snapshot(feature)
    store.write_prediction_event(prediction)
    key = feature["entity_id"]
    before = store.read_entity_state(key)
    cache = [
        store._entity_key(key, name) for name in ("features:sign", "latest_prediction")
    ]
    for name in cache:
        check(store.client.pexpire(name, 1), "missing cache key")
    time.sleep(0.05)
    check(not store.client.exists(*cache), "expected both cache entries to expire")
    at = feature["evaluation_timestamp"] - DELAY
    earlier = {"evaluation_timestamp": at, "sample_id": f"{key}-old"}
    for write, row in [
        (store.write_feature_snapshot, {**feature, **earlier}),
        (
            store.write_prediction_event,
            {
                **prediction,
                **earlier,
                "prediction_timestamp": at,
                "prediction_id": f"{key}-old",
            },
        ),
    ]:
        try:
            write(row)
        except ValueError as exc:
            check("stale" in str(exc), "unexpected rejection")
        else:
            raise RuntimeError("stale online write accepted")
        write(row, allow_stale_write=True)
    check(store.read_entity_state(key) == before, "stale update regressed clocks")
    check(not store.client.exists(*cache), "backfill replaced expired cache")
    for stream in [store.feature_stream_key(ZONE), store.prediction_stream_key(ZONE)]:
        check(store.client.xlen(stream) == 2, "stale history missing or duplicated")


def connection(port):
    return redis.Redis(
        host="127.0.0.1", port=port, socket_timeout=5, socket_connect_timeout=2
    )


def interrupt(url, port):
    db = HistoricalPostgreSQLRepository(url)
    insert = db.write_batch_manifest

    def abort(*args, **kwargs):
        insert(*args, **kwargs)
        os._exit(91)

    with patch.object(db, "write_batch_manifest", abort):
        store = RedisRealtimeStateStore(connection(port), zone_count=1)
        NightlyHistoricalBatchCoordinator(store, db).compact_zone(zone=ZONE)


def verify(db, port, store, edges):
    size = len(edges)
    tables = [
        db.transaction_events,
        db.feature_snapshots,
        db.prediction_events,
        db.label_events,
    ]
    writer = NightlyHistoricalBatchCoordinator(store, db)

    def cursors():
        return db.get_watermark(source_name=writer.source_name, zone=ZONE)

    def counts():
        with db.engine.connect() as conn:
            return [
                conn.scalar(select(func.count()).select_from(table))
                for table in [*tables, db.batch_manifests, db.ingestion_watermarks]
            ]

    initial = cursors()
    child = get_context("spawn").Process(
        target=interrupt, args=(db.connection_url, port)
    )
    child.start()
    child.join(90)
    if child.is_alive():
        child.kill()
        child.join()
    check(child.exitcode == 91, "fault did not reach pre-commit point")
    check(
        cursors() == initial and counts() == [0] * 6, "partial state after process exit"
    )

    barrier = Barrier(2, timeout=15)

    def race(limit):
        expected = cursors()
        barrier.wait()
        try:
            result = writer.compact_zone(
                zone=ZONE, maximum_stream_entries=limit, expected_watermark=expected
            )
            check(result.validation_disposition == "pass", "validation failed")
            return result
        except RuntimeError as exc:
            if str(exc) != "stale stream watermark":
                raise
            return None

    with ThreadPoolExecutor(2) as pool:
        winners = [m for m in pool.map(race, [size // 2, size]) if m is not None]
    check(len(winners) == 1, "expected one race winner")
    winner = winners[0]
    n = winner.transaction_event_count
    check(counts() == [n] * 4 + [1, 1], "mixed commit")
    retry = writer.compact_zone(
        zone=ZONE, maximum_stream_entries=n, expected_watermark=initial
    )
    check(retry == winner and counts() == [n] * 4 + [1, 1], "retry changed the receipt")
    if n < size:
        writer.compact_zone(zone=ZONE)
    check(
        writer.compact_zone(zone=ZONE).validation_disposition == "warn",
        "streams not drained",
    )
    final = counts()
    check(final == [size] * 4 + [1 + int(n < size), 1], "missing or duplicate rows")
    check(
        cursors()
        == {
            f"last_{name}_stream_id": store.client.xrevrange(
                getattr(store, f"{name}_stream_key")(ZONE), count=1
            )[0][0].decode()
            for name in ("transaction", "feature", "prediction", "label")
        },
        "incorrect cursor",
    )
    with db.engine.connect() as conn:
        feature = db.feature_snapshots.c
        label = db.label_events.c
        prediction = db.prediction_events.c
        observed = conn.execute(
            select(
                feature.sample_id,
                feature.features,
                prediction.fraud_probability,
                prediction.model_version,
                prediction.predicted_positive,
                label.label_value,
                label.label_available_timestamp,
            )
            .join(db.prediction_events, prediction.sample_id == feature.sample_id)
            .join(db.label_events, label.entity_id == feature.entity_id)
        )
        by_case = {r.sample_id: tuple(r[1:]) for r in observed}
    for row, vector, outcome in edges:
        served = row.get("served", {})
        score = served.get("score", vector["global_negative_rate"])
        expected = (
            vector,
            score,
            served.get("version", "1"),
            score >= served.get("threshold", 0.5),
            "Reported" if outcome["label"] else "Dismissed",
            datetime.fromisoformat(outcome["label_time"]).replace(tzinfo=None),
        )
        check(by_case.get(row["case_id"]) == expected, "feature/score/label mismatch")
    return {
        "rows": dict(zip([t.name for t in tables], final[:4], strict=True)),
        "manifests": final[4],
        "winning_batch": winner.checksum,
        "verified_joins": size,
        "precommit_exit": child.exitcode,
        "rollback_verified": True,
        "stale_writers_rejected": 1,
        "retry_exact": True,
        "cursors_at_tail": 4,
        "stale_after_ttl_rejected": 2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="local soc-sign-bitcoinalpha.csv.gz")
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument(
        "--replay", type=Path, help="completed Lifelong run, full monitor cohort only"
    )
    args = parser.parse_args()
    edges, source = read_edges(args.path, args.limit)
    if args.replay:
        observations = json.loads((args.replay / "observed.json").read_bytes())
        report = json.loads((args.replay / "report.json").read_bytes())
        source.update(bind_predictions(edges, observations, report))
    password = secrets.token_hex(16)
    with (
        disposable(
            "postgres:16-alpine",
            5432,
            "-e",
            "POSTGRES_PASSWORD",
            env={**os.environ, "POSTGRES_PASSWORD": password},
        ) as pg,
        disposable("redis:7-alpine", 6379) as port,
        connection(port) as client,
    ):
        db = HistoricalPostgreSQLRepository(
            f"postgresql+psycopg://postgres:{password}@127.0.0.1:{pg}/postgres?connect_timeout=3"
        )
        try:
            for attempt in range(60):
                try:
                    client.ping()
                    with db.engine.connect() as conn:
                        postgres = conn.scalar(text("SHOW server_version"))
                    break
                except (OperationalError, redis.ConnectionError):
                    if attempt == 59:
                        raise
                    time.sleep(0.5)
            db.create_schema()
            store = RedisRealtimeStateStore(client, zone_count=1)
            stale_probe(
                RedisRealtimeStateStore(client, namespace="ttl", zone_count=1),
                *publish(store, edges),
            )
            report = {
                "scope": "local signed-edge transport drill",
                "source": source,
                "postgres": postgres,
                "redis": client.info("server")["redis_version"],
                "psycopg": psycopg.__version__,
                "redis_py": redis.__version__,
                **verify(db, port, store, edges),
            }
        finally:
            db.engine.dispose()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
