"""Export Pydantic boundary contracts as repository-neutral JSON Schema."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "contracts"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    core = load_module(
        "temporal_contract_models",
        ROOT / "src" / "temporal_mle" / "contracts.py",
    )
    release = load_module(
        "temporal_release_models",
        ROOT
        / "src"
        / "temporal_mle"
        / "platform_integration"
        / "release_contracts.py",
    )
    models = {
        "feature_snapshot_v3_1.schema.json": core.FeatureSnapshotContract,
        "prediction_event_v1.schema.json": core.PredictionEventContract,
        "label_event_v1.schema.json": core.LabelEventContract,
        "training_dataset_v1.schema.json": release.TrainingDatasetManifest,
        "model_release_v1.schema.json": release.ModelReleaseManifest,
        "prediction_trace_v1.schema.json": release.PredictionTraceContract,
    }
    OUTPUT.mkdir(exist_ok=True)
    for filename, model in models.items():
        (OUTPUT / filename).write_text(
            json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        )
        print(filename)


if __name__ == "__main__":
    main()
