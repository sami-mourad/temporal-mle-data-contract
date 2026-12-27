"""Shared validation for pandas inputs crossing the optional SDK boundary."""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd


def utc_instant(value: object) -> pd.Timestamp:
    if not isinstance(value, datetime) and not (
        isinstance(value, str)
        and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)",
            value,
        )
    ):
        raise ValueError("expected a UTC-aware timestamp")
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("expected a UTC-aware timestamp")
    return timestamp.tz_convert("UTC")


def utc_series(values: pd.Series, *, allow_pending: bool = False) -> pd.Series:
    if not allow_pending and values.isna().any():
        raise ValueError(f"{values.name} contains null timestamps")
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC")
    return pd.to_datetime(values.map(utc_instant, na_action="ignore"), utc=True)


def validate_numeric(values: pd.Series) -> None:
    if (
        not pd.api.types.is_numeric_dtype(values)
        or pd.api.types.is_bool_dtype(values)
        or pd.api.types.is_complex_dtype(values)
        or values.isna().any()
        or not np.isfinite(values.to_numpy(dtype=float)).all()
    ):
        raise ValueError(f"{values.name} requires finite numeric values")
