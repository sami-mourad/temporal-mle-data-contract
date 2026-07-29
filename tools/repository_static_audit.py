"""Static repository audit that requires no optional runtime services."""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
issues = []
inventory = []
for path in sorted(ROOT.rglob("*")):
    if ".venv" in path.parts:
        continue
    if any(
        part in {"dist", "build", "__pycache__", ".pytest_cache", ".git"}
        or part.endswith(".egg-info")
        for part in path.parts
    ):
        continue
    if path.is_file():
        inventory.append(str(path.relative_to(ROOT)))
        if path.suffix == ".py":
            try:
                ast.parse(path.read_text())
            except SyntaxError as e:
                issues.append(f"syntax:{path.relative_to(ROOT)}:{e}")
for path in (ROOT / "src" / "temporal_mle").glob("*.py"):
    text = path.read_text()
    if re.search(r"(?<!collect_schema)\.collect\(\)", text) and path.name not in {
        "trajectory_feature_integrity.py",
        "scientific_sequence_feature_engine.py",
        "historical_stream_replay.py",
        "validation.py",
        "data_layer_orchestrator.py",
    }:
        issues.append(f"unexpected eager collect in core module:{path.name}")
for notebook in ROOT.rglob("*.ipynb"):
    try:
        obj = json.loads(notebook.read_text())
        assert obj.get("nbformat") == 4
    except Exception as e:
        issues.append(f"invalid notebook:{notebook.relative_to(ROOT)}:{e}")

feature_definitions = ROOT / "feature_repo" / "feature_definitions.py"
if feature_definitions.is_file():
    definition_text = feature_definitions.read_text()
    if "scan_parquet(" in definition_text or "read_parquet(" in definition_text:
        issues.append(
            "Feast repository definitions must consume release_config.json; "
            "import-time Parquet discovery is forbidden"
        )
release_example = ROOT / "feature_repo" / "release_config.example.json"
if not release_example.is_file():
    issues.append("missing feature_repo/release_config.example.json")
manifest = "\n".join(inventory) + "\n"
(ROOT / "REPOSITORY_MANIFEST.txt").write_text(manifest)
checks = []
for rel in inventory:
    if rel in {"SHA256SUMS.txt"}:
        continue
    p = ROOT / rel
    checks.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
(ROOT / "SHA256SUMS.txt").write_text("\n".join(checks) + "\n")
print(json.dumps({"file_count": len(inventory), "issues": issues}, indent=2))
sys.exit(1 if issues else 0)
