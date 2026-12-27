"""Read three complete H&M weeks locally, preserving ties at day resolution."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

SCHEMA = "hm-purchase-day/v1"
ARCHIVE_SHA256 = "5fcc90e80355e35aa04c04aa5c47587f4c6817eb3ba4ed3dc685b89a591559e3"
START = date(2018, 9, 20)
HEADER = b"t_dat,customer_id,article_id,price,sales_channel_id"
type Week = dict[bytes, list[tuple[int, int]]]


def weeks(lines: Iterator[bytes]) -> tuple[Week, Week, Week]:
    if next(lines, b"").strip() != HEADER:
        raise ValueError("unexpected transaction schema")
    result: tuple[Week, Week, Week] = ({}, {}, {})
    previous = -1
    for n, row in enumerate(lines, 1):
        if n > 2_000_000 or len(row) > 256:
            raise ValueError("purchase prefix exceeds budget")
        when, key, item, _, _ = row.split(b",")
        day = (date.fromisoformat(when.decode("ascii")) - START).days
        if day < 0 or day < previous or day > previous + 1:
            raise ValueError("unordered or missing purchase day")
        if day == 21:
            return result
        if len(key) != 64 or not item.isdigit() or len(item) != 10:
            raise ValueError("unexpected transaction key")
        result[day // 7].setdefault(bytes.fromhex(key.decode("ascii")), []).append(
            (day, int(item))
        )
        previous = day
    raise ValueError("next day required to close the final week")


def cutoff(index: int) -> date:
    if index not in (1, 2):
        raise ValueError("no such closed purchase window")
    return START + timedelta(days=index * 7)


def read(path: Path) -> tuple[Week, Week, Week]:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("expected pinned H&M transaction ZIP")
        stream.seek(0)
        with (
            ZipFile(stream) as archive,
            archive.open("transactions_train.csv") as source,
        ):
            return weeks(iter(source))
