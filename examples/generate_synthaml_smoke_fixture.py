"""Generate a deterministic SynthAML-shaped fixture for clean-checkout demos.

The fixture is not intended to imitate the full SynthAML generating process.
It exists to exercise source normalization, label-controlled selection,
pre-detection/detection support, channel decomposition, historical features,
and final feature-snapshot assembly without requiring the full research data.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path


def write_synthaml_smoke_fixture(
    output_directory: Path,
    *,
    entity_count: int = 16,
    reported_entity_count: int = 8,
    stagger: bool = False,
    anchor: datetime = datetime(2025, 1, 15, 12, 0),  # noqa: DTZ001 - v3.1 source CSV stores UTC without an offset
) -> tuple[Path, Path]:
    if entity_count < 8:
        raise ValueError("entity_count must be at least eight")
    if not 1 <= reported_entity_count < entity_count:
        raise ValueError("reported_entity_count must be inside the entity population")
    output_directory.mkdir(parents=True, exist_ok=True)
    alerts_path = output_directory / "synthetic_alerts_smoke.csv"
    transactions_path = output_directory / "synthetic_transactions_smoke.csv"

    with alerts_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["AlertID", "Outcome", "Date"],
        )
        writer.writeheader()
        for entity_id in range(1, entity_count + 1):
            writer.writerow(
                {
                    "AlertID": entity_id,
                    "Outcome": (
                        "Report" if entity_id <= reported_entity_count else "Dismiss"
                    ),
                    "Date": (anchor + timedelta(days=2)).date().isoformat(),
                }
            )

    with transactions_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["AlertID", "Timestamp", "Entry", "Type", "Size"],
        )
        writer.writeheader()
        for entity_id in range(1, entity_count + 1):
            transaction_count = 72 + (entity_id % 5) * 6
            # Interleave the two synthetic classes in pairs so an entire clock
            # group can be held out without selecting a cut by class.
            slot = (entity_id - 1) % reported_entity_count if stagger else 0
            start = anchor - timedelta(hours=transaction_count - 1 + 2 * slot)
            for position in range(transaction_count):
                timestamp = start + timedelta(hours=position)
                entry = "credit" if (position + entity_id) % 2 == 0 else "debit"
                transaction_type = "card" if (position + entity_id) % 3 else "wire"
                amount_basis = (
                    (entity_id % 4) * 20
                    + (position % 24)
                    + (
                        50
                        if entity_id <= reported_entity_count
                        and position > transaction_count - 12
                        else 0
                    )
                )
                size = (
                    float(amount_basis)
                    if entry == "credit"
                    else float(-amount_basis / 2)
                )
                writer.writerow(
                    {
                        "AlertID": entity_id,
                        "Timestamp": timestamp.isoformat(sep=" "),
                        "Entry": entry,
                        "Type": transaction_type,
                        "Size": size,
                    }
                )
    return alerts_path, transactions_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--stagger", action="store_true")
    args = parser.parse_args()
    alerts, transactions = write_synthaml_smoke_fixture(
        args.output_directory, stagger=args.stagger
    )
    print(f"alerts: {alerts}")
    print(f"transactions: {transactions}")


if __name__ == "__main__":
    main()
