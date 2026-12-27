"""Run with PYTHONPATH=src python -S -m temporal_reference."""

import argparse
import json
from pathlib import Path

from . import demo_records, demo_snapshot, load_snapshot, shadow_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a bounded binary-alert partition."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--source", type=Path, help="Raw JSONL input. Defaults to a synthetic fixture."
    )
    source.add_argument(
        "--write-fixture",
        type=Path,
        help="Create an example JSONL file without overwriting.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Include case rows and later feedback."
    )
    args = parser.parse_args()
    try:
        snapshot = load_snapshot(args.source) if args.source else demo_snapshot()
        if args.write_fixture:
            with args.write_fixture.open("x", encoding="utf-8") as target:
                for record in demo_records():
                    print(
                        json.dumps(record, sort_keys=True, allow_nan=False), file=target
                    )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not args.json:
        snapshot["shadow"] = shadow_evaluation(snapshot)
        snapshot = {
            k: v
            for k, v in snapshot.items()
            if k not in {"train", "evaluation", "outcomes"}
        }
    print(json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
