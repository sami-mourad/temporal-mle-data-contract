"""Dependency-light release hygiene and Python syntax verifier."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from release_sources import release_sources  # noqa: E402

FORBIDDEN_FILES = {"pyproject-prev.toml"}


def main() -> None:
    issues: list[str] = []
    for path in release_sources(ROOT):
        rel = path.relative_to(ROOT)
        if path.name in FORBIDDEN_FILES or "obsolete" in path.name.lower():
            issues.append(f"forbidden file: {rel}")
        if path.suffix == ".py":
            try:
                ast.parse(path.read_text(), filename=str(rel))
            except SyntaxError as error:
                issues.append(f"syntax error {rel}: {error}")
        if path.suffix == ".ipynb":
            try:
                notebook = json.loads(path.read_text())
                if notebook.get("nbformat") != 4:
                    issues.append(f"unexpected notebook format: {rel}")
            except (ValueError, OSError, AttributeError) as error:
                issues.append(f"invalid notebook {rel}: {error}")
    if issues:
        raise SystemExit("\n".join(issues))
    print("clean checkout verification passed")


if __name__ == "__main__":
    main()
