"""Release hygiene must tolerate local replay state while checking actual source."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _environment() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_environment(),
        check=True,
    )


def _run(repo: Path, tool: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-ISB", f"tools/{tool}.py"],
        cwd=repo,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def release(tmp_path: Path) -> Path:
    (tmp_path / "tools").mkdir()
    for name in ("verify_clean_checkout", "repository_static_audit", "release_sources"):
        shutil.copy(ROOT / f"tools/{name}.py", tmp_path / "tools")
    (tmp_path / "feature_repo").mkdir()
    (tmp_path / "feature_repo/release_config.example.json").write_text("{}")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/example.py").write_text("x = 1\n")
    return tmp_path


@pytest.mark.parametrize("use_index", [False, True])
def test_sources_stable_after_local_replay(release: Path, use_index: bool) -> None:
    wanted = sorted(
        path.relative_to(release).as_posix()
        for path in release.rglob("*")
        if path.is_file()
    )
    if use_index:
        _git(release, "init", "-q")
        _git(release, "add", "-f", "--", *wanted)
        (release / "src/untracked.py").write_text("invalid syntax")
    for name in (
        ".env",
        "data/raw.csv",
        ".venv/broken.py",
        "feature_repo/release_config.json",
        "src/__pycache__/example.pyc",
        ".pytest_cache/v/cache/nodeids",
        "data/private.ipynb",
        "feature_repo/local.yaml",
        "scratch.md",
    ):
        path = release / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("local state")
    expected = [
        f"{hashlib.sha256((release / name).read_bytes()).hexdigest()}  {name}"
        for name in wanted
    ]
    for _ in range(2):
        _run(release, "verify_clean_checkout").check_returncode()
        _run(release, "repository_static_audit").check_returncode()
        assert (release / "REPOSITORY_MANIFEST.txt").read_text().splitlines() == wanted
        assert (release / "SHA256SUMS.txt").read_text().splitlines() == expected


@pytest.mark.parametrize("tool", ["verify_clean_checkout", "repository_static_audit"])
def test_tracked_private_file_and_invalid_source_fail(release: Path, tool: str) -> None:
    _git(release, "init", "-q")
    _git(release, "add", "-f", "--", "feature_repo", "src", "tools")
    (release / ".env").write_text("local state")
    _git(release, "add", "-f", "--", ".env")
    result = _run(release, tool)
    assert result.returncode != 0 and "Unexpected release input" in result.stderr
    _git(release, "rm", "--cached", "-q", "--", ".env")
    (release / "src/example.py").write_text("invalid syntax")
    result = _run(release, tool)
    assert result.returncode != 0 and "src/example.py" in result.stdout + result.stderr


def test_archive_rejects_link_to_private_file(release: Path) -> None:
    private = release / ".env"
    private.write_text("local state")
    (release / "src/linked.py").symlink_to(private)
    result = _run(release, "repository_static_audit")
    assert result.returncode != 0 and "Unexpected release input" in result.stderr
    assert not (release / "SHA256SUMS.txt").exists()
