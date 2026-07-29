"""Verify the configured Feast source path and SHA-256 before publication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_mle import FeastRepositoryReleaseConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("feature_repo/release_config.json"),
    )
    args = parser.parse_args()
    config = FeastRepositoryReleaseConfig.read_json(args.config)
    source = config.validate_source(args.config, verify_hash=True)
    print(
        json.dumps(
            {**config.summary(args.config), "validated_source": str(source)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
