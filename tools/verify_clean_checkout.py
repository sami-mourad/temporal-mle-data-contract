"""Dependency-light release hygiene and Python syntax verifier."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
FORBIDDEN_FILES = {"pyproject-prev.toml"}


def main() -> None:
    issues: list[str] = []
    for path in ROOT.rglob("*"):
        if ".venv" in path.parts:
            continue
        rel = path.relative_to(ROOT)
        if any(part in FORBIDDEN_PARTS for part in rel.parts):
            issues.append(f"runtime artifact: {rel}")
        if (
            path.name in FORBIDDEN_FILES
            or path.suffix == ".pyc"
            or "obsolete" in path.name.lower()
        ):
            issues.append(f"forbidden file: {rel}")
        if path.is_file() and path.suffix == ".py":
            try:
                # print('try')
                # print(path.read_text())
                ast.parse(path.read_text(), filename=str(rel))
            except SyntaxError as error:
                issues.append(f"syntax error {rel}: {error}")
        if path.is_file() and path.suffix == ".ipynb":
            try:
                notebook = json.loads(path.read_text())
                if notebook.get("nbformat") != 4:
                    issues.append(f"unexpected notebook format: {rel}")
            except Exception as error:
                issues.append(f"invalid notebook {rel}: {error}")
    if issues:
        raise SystemExit("\n".join(issues))
    print("clean checkout verification passed")


if __name__ == "__main__":
    main()
