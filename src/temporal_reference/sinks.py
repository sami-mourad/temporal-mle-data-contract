"""Bounded routing of labelled source observations, separate from model inputs."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from .domains import DomainContract
from .records import MAX_RECORDS, Record, digest


@dataclass(frozen=True)
class Observation:
    contract: DomainContract
    case_id: str
    clock: int
    raw_values: tuple[float, ...]
    label: int


Sink = Callable[[Observation], None]


def stream(
    contract: DomainContract,
    rows: Iterable[Observation],
    sinks: Mapping[DomainContract, Sink],
    *,
    cardinality_cap: int = MAX_RECORDS,
) -> Record:
    """Deliver each distinct key once per call. Use a private staging sink until success."""
    if type(cardinality_cap) is not int or not 1 <= cardinality_cap <= MAX_RECORDS:
        raise ValueError("invalid cardinality limit")
    if contract not in sinks or contract.task not in {"binary", "multiclass"}:
        raise ValueError(f"adapter review required for {contract.schema}")
    sink = sinks[contract]
    seen: dict[str, str] = {}
    deliveries = 0
    for deliveries, row in enumerate(rows, 1):
        if deliveries > MAX_RECORDS:
            raise ValueError("delivery limit exceeded")
        contract.require(row.contract)
        contract.check_label(row.label)
        if (
            type(row.case_id) is not str
            or not row.case_id.strip()
            or len(row.case_id) > 256
            or type(row.clock) is not int
            or row.clock < 0
            or type(row.raw_values) is not tuple
            or not 1 <= len(row.raw_values) <= 1024
            or any(
                type(value) is not float or not math.isfinite(value)
                for value in row.raw_values
            )
        ):
            raise ValueError("invalid observation")
        fingerprint = digest([row.clock, row.raw_values, row.label])
        if row.case_id in seen:
            if seen[row.case_id] != fingerprint:
                raise ValueError("conflicting replay")
            continue
        if len(seen) >= cardinality_cap:
            raise ValueError("cardinality limit exceeded")
        seen[row.case_id] = fingerprint
        sink(row)
    if not seen:
        raise ValueError("empty stream")
    return {
        "schema": contract.schema,
        "cardinality_cap": cardinality_cap,
        "deliveries": deliveries,
        "emitted": len(seen),
        "duplicates": deliveries - len(seen),
    }
