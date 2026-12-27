"""Standalone temporal reference. Requires only the Python standard library."""

from .records import demo_records
from .snapshot import (
    build_snapshot,
    demo_snapshot,
    input_digest,
    load_snapshot,
    sampled_rows,
    shadow_evaluation,
)

__all__ = [
    "build_snapshot",
    "demo_records",
    "demo_snapshot",
    "input_digest",
    "load_snapshot",
    "sampled_rows",
    "shadow_evaluation",
]
