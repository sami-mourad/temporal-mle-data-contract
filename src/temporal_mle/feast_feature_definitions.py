"""Explicit Feast definitions for already-materialised temporal feature rows."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta


class FeastFeatureDefinitions:
    """Build Feast registry objects from an explicit Parquet feature contract."""

    @staticmethod
    def _dtype(name: str):
        from feast.types import Bool, Float64, Int64, String

        mapping = {"BOOL": Bool, "FLOAT64": Float64, "INT64": Int64, "STRING": String}
        try:
            return mapping[name.upper()]
        except KeyError as error:
            raise ValueError(f"unsupported Feast dtype: {name}") from error

    @staticmethod
    def infer_schema(
        polars_schema: Mapping[str, object],
        *,
        exclude: tuple[str, ...] = (),
    ) -> dict[str, str]:
        import polars as pl

        result: dict[str, str] = {}
        for name, dtype in polars_schema.items():
            if name in exclude:
                continue
            if dtype == pl.Boolean:
                result[name] = "BOOL"
            elif dtype.is_integer():
                result[name] = "INT64"
            elif dtype.is_float():
                result[name] = "FLOAT64"
            elif dtype in {pl.String, pl.Categorical, pl.Enum}:
                result[name] = "STRING"
            else:
                raise ValueError(
                    f"column {name!r} has unsupported Feast dtype {dtype!r}"
                )
        return result

    @classmethod
    def build(
        cls,
        *,
        parquet_path: str,
        feature_schema: Mapping[str, str],
        entity_name: str = "aml_alert",
        join_key: str = "AlertID",
        feature_view_name: str = "aml_temporal_detection_features_v3",
        feature_service_name: str = "aml_temporal_detection_service_v3",
        event_timestamp_column: str = "evaluation_timestamp",
        created_timestamp_column: str | None = None,
        time_to_live: timedelta = timedelta(days=370),
    ) -> dict[str, object]:
        from feast import (
            Entity,
            FeatureService,
            FeatureView,
            Field,
            FileSource,
            ValueType,
        )

        source_arguments = {
            "path": parquet_path,
            "timestamp_field": event_timestamp_column,
        }
        if created_timestamp_column:
            source_arguments["created_timestamp_column"] = created_timestamp_column
        source = FileSource(**source_arguments)
        entity = Entity(
            name=entity_name,
            join_keys=[join_key],
            value_type=ValueType.INT64,
        )
        feature_view = FeatureView(
            name=feature_view_name,
            entities=[entity],
            ttl=time_to_live,
            schema=[
                Field(name=name, dtype=cls._dtype(dtype))
                for name, dtype in feature_schema.items()
            ],
            source=source,
            online=True,
            tags={
                "domain": "anti_money_laundering",
                "owner": "mle_platform",
                "temporal_contract": "event_anchor_delayed_supervision_integrity_v3",
            },
        )
        feature_service = FeatureService(
            name=feature_service_name,
            features=[feature_view],
            tags={"model_family": "aml_temporal_detection"},
        )
        return {
            "entity": entity,
            "source": source,
            "feature_view": feature_view,
            "feature_service": feature_service,
        }
