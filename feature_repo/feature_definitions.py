"""Feast repository objects for one explicit temporal-feature release.

Before ``feast apply``, generate ``release_config.json`` with:

    poetry run python tools/configure_feast_release.py \
      --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
      --release-id demo-v1

Feast import now reads only the release JSON.  It never discovers or scans a
working-directory-relative Parquet file implicitly.
"""

from __future__ import annotations

import os
from pathlib import Path

from temporal_mle import FeastRepositoryReleaseConfig

CONFIG_PATH = Path(
    os.environ.get(
        "TEMPORAL_FEAST_RELEASE_CONFIG",
        Path(__file__).with_name("release_config.json"),
    )
).resolve()

if not CONFIG_PATH.is_file():
    raise RuntimeError(
        "Missing Feast release configuration. Generate it with "
        "tools/configure_feast_release.py or set TEMPORAL_FEAST_RELEASE_CONFIG. "
        f"Expected: {CONFIG_PATH}"
    )

release_config = FeastRepositoryReleaseConfig.read_json(CONFIG_PATH)
objects = release_config.build_objects(CONFIG_PATH)

aml_alert = objects["entity"]
aml_temporal_feature_source = objects["source"]
aml_temporal_detection_features_v3_1 = objects["feature_view"]
aml_temporal_detection_service_v3_1 = objects["feature_service"]
