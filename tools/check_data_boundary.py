"""Exercise the canonical small snapshot without an interpreter site or SDK."""

import json
import sys
from pathlib import Path

if not sys.flags.isolated or not sys.flags.no_site:
    raise SystemExit("run python -ISB tools/check_data_boundary.py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from temporal_reference import demo_snapshot  # noqa: E402

data = demo_snapshot()
if not data or "train" not in data or "evaluation" not in data:
    raise SystemExit("incomplete snapshot")
if "mle_platform" in sys.modules or any(
    k in sys.modules
    for k in ("mlflow", "bentoml", "feast", "polars", "pandas", "dagster")
):
    raise SystemExit("unexpected control or SDK dependency")
print(json.dumps({"train": len(data["train"]), "evaluation": len(data["evaluation"])}))
