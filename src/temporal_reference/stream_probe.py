"""Stream pinned SNAP or UCI source records through a disposable JSONL sink."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tempfile
import time
import tracemalloc
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

from .domains import GAS, SIGN, DomainContract
from .edges import CSV_SHA256, read_edges
from .gas import ARCHIVE_SHA256, read_batch
from .records import Record
from .sinks import Observation, stream


def _sign(path: Path) -> Iterator[Observation]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as raw:
        # Hash in one pass before yielding any observations to the sink.
        sha = hashlib.sha256()
        while chunk := raw.read(65536):
            sha.update(chunk)
        if sha.hexdigest() != CSV_SHA256:
            raise ValueError("unexpected Bitcoin Alpha CSV digest")
        raw.seek(0)
        for e in read_edges(line.decode("ascii") for line in raw):
            yield Observation(SIGN, e.case_id, e.event, (float(e.rating),), e.label)


def _gas(path: Path) -> Iterator[Observation]:
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("unexpected UCI 270 archive digest")
        raw.seek(0)
        with ZipFile(raw) as archive:
            for batch in range(1, 11):
                with archive.open(f"batch{batch}.dat") as source:
                    readings = read_batch(line.decode("ascii") for line in source)
                    for i, r in enumerate(readings, 1):
                        yield Observation(GAS, f"{batch}/{i}", batch, r.features, r.gas)


def measure(path: Path, contract: DomainContract) -> Record:
    adapters = {GAS: _gas, SIGN: _sign}
    if contract not in adapters:
        raise ValueError(f"adapter review required for {contract.schema}")
    started = time.perf_counter()
    tracemalloc.start()
    try:
        with tempfile.TemporaryFile("w+b") as stage:

            def write(row: Observation) -> None:
                payload = [
                    row.contract.schema,
                    row.case_id,
                    row.clock,
                    row.raw_values,
                    row.label,
                ]
                stage.write(
                    (
                        json.dumps(payload, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode()
                )

            result = stream(contract, adapters[contract](path), {contract: write})
            stage.flush()
            size = stage.tell()
            stage.seek(0)
            checksum = hashlib.file_digest(stage, "sha256").hexdigest()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        **result,
        "sink": "temporary_jsonl",
        "output_bytes": size,
        "output_sha256": checksum,
        "python_peak_bytes": peak,
        "seconds": round(time.perf_counter() - started, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["sign", "gas"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                measure(args.path, {"sign": SIGN, "gas": GAS}[args.domain]), indent=2
            )
        )
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))
