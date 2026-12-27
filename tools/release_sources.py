"""Choose reproducible release inputs without traversing local data or environments."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# An unpacked source archive has no Git index. Include only source locations,
# never checkout-specific Feast bindings or generated release inventories.
ARCHIVE_GLOBS = (
    ".github/workflows/*.yml",
    ".github/workflows/*.yaml",
    ".gitignore",
    ".pre-commit-config.yaml",
    "README.md",
    "RELEASE_NOTES.md",
    "CHANGELOG.md",
    "LICENSE",
    "MANIFEST.in",
    "Makefile",
    "TERMINOLOGY_INDEX.txt",
    "poetry.lock",
    "pyproject.toml",
    "pyproject-prev.toml",
    "contracts/*.schema.json",
    "docs/**/*.md",
    "examples/*.py",
    "feature_repo/*.py",
    "feature_repo/feature_store.yaml",
    "feature_repo/feature_store.redis.yaml",
    "feature_repo/README.md",
    "feature_repo/release_config.example.json",
    "notebooks/*.ipynb",
    "sql/*.sql",
    "src/**/*.py",
    "tests/**/*.py",
    "tools/*.py",
    "tools/*.sh",
    "tools/*.html",
)
PRIVATE_FILES = {"release_config.json", "REPOSITORY_MANIFEST.txt", "SHA256SUMS.txt"}
PRIVATE_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", "data"}


def release_sources(root: Path) -> list[Path]:
    """Read working files selected by the index, or packaged source in an archive."""
    if (root / ".git").exists():
        raw = subprocess.check_output(["git", "-C", root, "ls-files", "-z"])
        paths = {root / os.fsdecode(item) for item in raw.split(b"\0") if item}
    else:
        paths = {
            path
            for pattern in ARCHIVE_GLOBS
            for path in root.glob(pattern)
            if not any(
                part.startswith(".") or part == "__pycache__"
                for part in path.relative_to(root).parts
                if part not in {".github", ".gitignore", ".pre-commit-config.yaml"}
            )
        }
    for path in paths:
        rel = path.relative_to(root)
        if (
            any(ch in rel.as_posix() for ch in "\n\r\\")
            or not path.is_file()
            or path.resolve() != path
            or path.name.startswith(".env")
            or path.name in PRIVATE_FILES
            or path.suffix in {".pyc", ".db", ".sqlite", ".sqlite3", ".pem", ".key"}
            or PRIVATE_PARTS.intersection(rel.parts)
        ):
            raise SystemExit(f"Unexpected release input: {rel}")
    if not paths:
        raise SystemExit("No release sources found")
    return sorted(paths, key=lambda path: path.as_posix())
