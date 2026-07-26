"""Explain and verify which optional demo SDKs are installed.

Pytest integration files use ``pytest.importorskip`` deliberately.  A skipped
file therefore means the current Poetry environment does not contain its
optional SDK; it does not mean the test passed.  Run this doctor before the SDK
suite so missing extras are reported as an actionable table.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from importlib import metadata

PROFILES: dict[str, tuple[tuple[str, str], ...]] = {
    "core": (
        ("polars", "polars"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pydantic", "pydantic"),
        ("sqlalchemy", "sqlalchemy"),
        ("pyarrow", "pyarrow"),
        ("pytest", "pytest"),
    ),
    "feast": (("feast", "feast"), ("pandas", "pandas")),
    "mlflow": (
        ("mlflow", "mlflow"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
    ),
    "bentoml": (
        ("bentoml", "bentoml"),
        ("mlflow", "mlflow"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
    ),
    "evidently": (
        ("evidently", "evidently"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
    ),
    "notebook": (
        ("jupyterlab", "jupyterlab"),
        ("nbformat", "nbformat"),
        ("matplotlib", "matplotlib"),
        ("pandas", "pandas"),
    ),
}
PROFILES["sdk"] = tuple(
    dict.fromkeys(
        dependency
        for name in ("feast", "mlflow", "bentoml", "evidently")
        for dependency in PROFILES[name]
    )
)
PROFILES["all"] = tuple(
    dict.fromkeys(
        dependency
        for name in ("core", "sdk", "notebook")
        for dependency in PROFILES[name]
    )
)


def inspect_profile(profile: str) -> list[dict[str, str | bool | None]]:
    rows: list[dict[str, str | bool | None]] = []
    for import_name, distribution_name in PROFILES[profile]:
        installed = importlib.util.find_spec(import_name) is not None
        version = None
        if installed:
            try:
                version = metadata.version(distribution_name)
            except metadata.PackageNotFoundError:
                version = "importable; distribution metadata unavailable"
        rows.append(
            {
                "import": import_name,
                "distribution": distribution_name,
                "installed": installed,
                "version": version,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="all")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = inspect_profile(args.profile)
    missing = [row for row in rows if not row["installed"]]
    if args.json:
        print(json.dumps({"profile": args.profile, "dependencies": rows}, indent=2))
    else:
        print(f"Environment profile: {args.profile}")
        for row in rows:
            status = "OK" if row["installed"] else "MISSING"
            version = f" ({row['version']})" if row["version"] else ""
            print(f"{status:7} {row['import']:<18} <- {row['distribution']}{version}")
    if missing:
        names = ", ".join(str(row["distribution"]) for row in missing)
        raise SystemExit(
            f"\nMissing distributions: {names}\n"
            "Install the complete launch environment with:\n"
            "  poetry sync --all-extras\n"
            "Then rerun this doctor through Poetry:\n"
            "  poetry run python tools/verify_demo_environment.py --profile all"
        )
    print("\nEnvironment contract passed.")


if __name__ == "__main__":
    main()
