"""Thin lifecycle boundary around Feast retrieval and online materialisation.

The class deliberately begins *after* feature calculation.  It consumes an
approved, versioned feature table and proves the two Feast journeys required by
this repository:

1. point-in-time historical retrieval for training; and
2. materialisation followed by low-latency online retrieval for serving.

It does not accept raw transaction events and it does not calculate features.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from threading import Lock
from typing import Any


class _SQLiteClock:
    """Keep the SQLite TIMESTAMP decoder compatible during concurrent Feast reads.

    Feast 0.64 stores Unix seconds for naive UTC wall times, while IPython
    registers an ISO-only converter for the same process-wide SQLite type.
    Restore the caller's converter after the last concurrent reader leaves.
    """

    def __init__(self) -> None:
        self.lock = Lock()
        self.readers = 0
        self.prior: Callable[[bytes], Any] | None = None

    @staticmethod
    def decode(value: bytes) -> datetime:
        if value.removeprefix(b"-").isdigit():
            # Mirror Feast's datetime.timestamp()/fromtimestamp() round trip.
            return (
                datetime.fromtimestamp(int(value), UTC)
                .astimezone()
                .replace(tzinfo=None)
            )
        return datetime.fromisoformat(value.decode("ascii"))

    @contextmanager
    def reading(self) -> Iterator[None]:
        with self.lock:
            if not self.readers:
                self.prior = sqlite3.converters.get("TIMESTAMP")
                sqlite3.register_converter("timestamp", self.decode)
            self.readers += 1
        try:
            yield
        finally:
            with self.lock:
                self.readers -= 1
                if (
                    not self.readers
                    and sqlite3.converters.get("TIMESTAMP") is self.decode
                ):
                    if self.prior is None:
                        sqlite3.converters.pop("TIMESTAMP", None)
                    else:
                        sqlite3.register_converter("timestamp", self.prior)


_clock = _SQLiteClock()


class FeastPointInTimeMaterializer:
    """Use one Feast registry for historical training retrieval and online serving."""

    def __init__(self, repository_path: str) -> None:
        from feast import FeatureStore

        self.store = FeatureStore(repo_path=repository_path)

    def apply(self, objects: Sequence[Any]) -> None:
        """Apply already-constructed Feast objects to the local registry.

        Keeping this method on the adapter makes examples and tests independent
        of the Feast CLI while preserving the same registry semantics.
        """
        self.store.apply(list(objects))

    def build_training_set(
        self,
        *,
        entity_dataframe: Any,
        feature_service_name: str | None = None,
        feature_references: Sequence[str] | None = None,
        full_feature_names: bool = True,
    ) -> Any:
        """Return the point-in-time-correct historical feature table as Arrow."""
        if bool(feature_service_name) == bool(feature_references):
            raise ValueError(
                "provide exactly one of feature_service_name or feature_references"
            )
        features: Any = (
            self.store.get_feature_service(feature_service_name)
            if feature_service_name
            else list(feature_references or ())
        )
        return self.store.get_historical_features(
            entity_df=entity_dataframe,
            features=features,
            full_feature_names=full_feature_names,
        ).to_arrow()

    def materialize(
        self,
        *,
        start: datetime,
        end: datetime,
        feature_views: Sequence[str] | None = None,
    ) -> None:
        """Materialise approved offline feature rows into the online store."""
        if end <= start:
            raise ValueError("end must be later than start")
        self.store.materialize(
            start_date=start,
            end_date=end,
            feature_views=list(feature_views) if feature_views else None,
        )

    def materialize_incremental(self, *, end: datetime) -> None:
        self.store.materialize_incremental(end_date=end)

    def push_features(
        self,
        *,
        push_source_name: str,
        feature_dataframe: Any,
        write_to_online_store: bool = True,
        write_to_offline_store: bool = False,
    ) -> None:
        """Push already-validated feature rows, never raw transaction events.

        The raw-event Redis namespace in ``RedisRealtimeStateStore`` and the
        Feast online store are separate responsibilities. Feast receives
        versioned feature rows after transformation and schema validation.
        """
        from feast.data_source import PushMode

        if not write_to_online_store and not write_to_offline_store:
            raise ValueError("at least one Feast push destination must be enabled")
        if write_to_online_store and write_to_offline_store:
            mode = PushMode.ONLINE_AND_OFFLINE
        elif write_to_online_store:
            mode = PushMode.ONLINE
        else:
            mode = PushMode.OFFLINE
        self.store.push(
            push_source_name=push_source_name,
            df=feature_dataframe,
            to=mode,
        )

    def online_features(
        self,
        *,
        feature_service_name: str,
        entity_rows: Sequence[Mapping[str, Any]],
        full_feature_names: bool = True,
        include_event_timestamps: bool = False,
    ) -> Mapping[str, list[Any]]:
        """Retrieve the latest materialised feature values for serving."""
        service = self.store.get_feature_service(feature_service_name)
        local = getattr(self.store.config.online_store, "type", None) == "sqlite"
        with _clock.reading() if local else nullcontext():
            response = self.store.get_online_features(
                features=service,
                entity_rows=[dict(row) for row in entity_rows],
                full_feature_names=full_feature_names,
            )
            return (
                response.to_dict(include_event_timestamps=True)
                if include_event_timestamps
                else response.to_dict()
            )

    @staticmethod
    def _resolve_feature_column(
        columns: Sequence[str],
        *,
        feature_name: str,
        feature_view_name: str | None = None,
        preferred_separator: str,
        fallback_separator: str,
        side: str,
    ) -> str:
        # Unprefixed results when full_feature_names=False.
        if feature_name in columns:
            return feature_name

        if feature_view_name is not None:
            candidates = (
                f"{feature_view_name}{preferred_separator}{feature_name}",
                f"{feature_view_name}{fallback_separator}{feature_name}",
            )
            matches = [candidate for candidate in candidates if candidate in columns]
        else:
            # Compatibility fallback, but never silently choose an ambiguous match.
            matches = [
                column
                for column in columns
                if column.endswith(f"{preferred_separator}{feature_name}")
            ]
            if not matches:
                matches = [
                    column
                    for column in columns
                    if column.endswith(f"{fallback_separator}{feature_name}")
                ]

        if len(matches) != 1:
            raise ValueError(
                f"{side} feature resolution for {feature_name!r} expected one "
                f"column but found {matches}. Pass feature_view_name explicitly."
            )

        return matches[0]

    @staticmethod
    def parity_report(
        *,
        historical_table: Any,
        online_features: Mapping[str, Sequence[Any]],
        entity_column: str,
        feature_columns: Sequence[str],
        feature_view_name: str | None = None,
        absolute_tolerance: float = 1e-10,
    ) -> Any:
        """Build a long offline/online parity table.

        ``historical_table`` may be a PyArrow table, pandas DataFrame, or Polars
        DataFrame.  The caller should pass historical rows evaluated at the same
        endpoint that was materialised online.  One output row represents one
        entity-feature comparison.
        """
        import polars as pl

        if absolute_tolerance < 0:
            raise ValueError("absolute_tolerance cannot be negative")

        if isinstance(historical_table, pl.DataFrame):
            offline = historical_table
        elif hasattr(historical_table, "to_pandas"):
            offline = pl.from_pandas(historical_table.to_pandas())
        else:
            offline = pl.DataFrame(historical_table)

        online = pl.DataFrame(dict(online_features))
        if entity_column not in online.columns:
            # Feast may return the entity under an unprefixed join key while
            # feature values use full feature-view names.  The entity is still
            # required as an explicit comparison key.
            raise ValueError(
                f"online result is missing entity column {entity_column!r}"
            )
        if offline.select(pl.col(entity_column).n_unique()).item() != offline.height:
            raise ValueError("historical parity input must have one row per entity")
        if online.select(pl.col(entity_column).n_unique()).item() != online.height:
            raise ValueError("online parity input must have one row per entity")

        rows: list[dict[str, object]] = []
        offline_rows = {
            row[entity_column]: row for row in offline.iter_rows(named=True)
        }
        online_rows = {row[entity_column]: row for row in online.iter_rows(named=True)}
        if set(offline_rows) != set(online_rows):
            raise ValueError("offline and online entity populations differ")

        for entity_value in sorted(offline_rows, key=str):
            offline_row = offline_rows[entity_value]
            online_row = online_rows[entity_value]
            for feature_name in feature_columns:
                # offline_candidates = [
                #     feature_name,
                #     *[
                #         name
                #         for name in offline.columns
                #         if name.endswith(f"__{feature_name}")
                #     ],
                # ]
                # online_candidates = [
                #     feature_name,
                #     *[
                #         name
                #         for name in online.columns
                #         if name.endswith(f":{feature_name}")
                #         or name.endswith(f"__{feature_name}")
                #     ],
                # ]
                # offline_name = next(
                #     (name for name in offline_candidates if name in offline.columns),
                #     None,
                # )
                # online_name = next(
                #     (name for name in online_candidates if name in online.columns),
                #     None,
                # )
                # if offline_name is None or online_name is None:
                #     raise ValueError(
                #         f"feature {feature_name!r} is absent from offline or online result"
                #     )
                offline_name = FeastPointInTimeMaterializer._resolve_feature_column(
                    offline.columns,
                    feature_name=feature_name,
                    feature_view_name=feature_view_name,
                    preferred_separator="__",
                    fallback_separator=":",
                    side="offline",
                )
                online_name = FeastPointInTimeMaterializer._resolve_feature_column(
                    online.columns,
                    feature_name=feature_name,
                    feature_view_name=feature_view_name,
                    preferred_separator=":",
                    fallback_separator="__",
                    side="online",
                )
                offline_value = offline_row[offline_name]
                online_value = online_row[online_name]
                if offline_value is None or online_value is None:
                    difference = None
                    passes = offline_value is None and online_value is None
                elif isinstance(offline_value, bool) or isinstance(online_value, bool):
                    difference = (
                        0.0 if bool(offline_value) == bool(online_value) else 1.0
                    )
                    passes = bool(offline_value) == bool(online_value)
                elif isinstance(offline_value, (int, float)) and isinstance(
                    online_value, (int, float)
                ):
                    difference = abs(float(offline_value) - float(online_value))
                    passes = difference <= absolute_tolerance
                else:
                    difference = 0.0 if offline_value == online_value else None
                    passes = offline_value == online_value
                rows.append(
                    {
                        entity_column: entity_value,
                        "feature_name": feature_name,
                        "offline_value": offline_value,
                        "online_value": online_value,
                        "absolute_difference": difference,
                        "passes_parity": passes,
                    }
                )
        return pl.DataFrame(rows)
