"""Static repository audit that requires no optional runtime services."""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import sys
from tempfile import NamedTemporaryFile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from release_sources import release_sources  # noqa: E402


def publish(name: str, text: str) -> None:
    with NamedTemporaryFile("w", dir=ROOT, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    pathlib.Path(tmp.name).replace(ROOT / name)


issues = []
sources = release_sources(ROOT)
inventory = [path.relative_to(ROOT).as_posix() for path in sources]
for path in sources:
    if path.suffix == ".py":
        try:
            ast.parse(path.read_text())
        except SyntaxError as e:
            issues.append(f"syntax:{path.relative_to(ROOT)}:{e}")
    if path.parent != ROOT / "src" / "temporal_mle" or path.suffix != ".py":
        continue
    text = path.read_text()
    if re.search(r"(?<!collect_schema)\.collect\(\)", text) and path.name not in {
        "trajectory_feature_integrity.py",
        "scientific_sequence_feature_engine.py",
        "historical_stream_replay.py",
        "validation.py",
        "data_layer_orchestrator.py",
    }:
        issues.append(f"unexpected eager collect in core module:{path.name}")
for notebook in sources:
    if notebook.suffix != ".ipynb":
        continue
    try:
        obj = json.loads(notebook.read_text())
        if obj.get("nbformat") != 4:
            raise ValueError("expected nbformat 4")
    except (ValueError, OSError, AttributeError) as e:
        issues.append(f"invalid notebook:{notebook.relative_to(ROOT)}:{e}")

feature_definitions = ROOT / "feature_repo" / "feature_definitions.py"
if feature_definitions in sources:
    definition_text = feature_definitions.read_text()
    if "scan_parquet(" in definition_text or "read_parquet(" in definition_text:
        issues.append(
            "Feast repository definitions must consume release_config.json; "
            "import-time Parquet discovery is forbidden"
        )
release_example = ROOT / "feature_repo" / "release_config.example.json"
if release_example not in sources:
    issues.append("missing feature_repo/release_config.example.json")
print(json.dumps({"file_count": len(inventory), "issues": issues}, indent=2))
if issues:
    sys.exit(1)
checks = [
    f"{hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()}  {rel}"
    for rel in inventory
]
publish("REPOSITORY_MANIFEST.txt", "\n".join(inventory) + "\n")
publish("SHA256SUMS.txt", "\n".join(checks) + "\n")
