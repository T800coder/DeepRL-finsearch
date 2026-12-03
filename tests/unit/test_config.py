from pathlib import Path

import pytest

from finrl.config import find_repo_root, load_paths


def test_find_repo_root_locates_pyproject() -> None:
    root = find_repo_root()
    assert (root / "pyproject.toml").is_file()


def test_load_paths_uses_expected_subdirectories(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='finsearch-drl'\n", encoding="utf-8")
    paths = load_paths(tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.data_raw == tmp_path.resolve() / "data" / "raw"
    assert paths.data_curated == tmp_path.resolve() / "data" / "curated"
    assert paths.runs_dir == tmp_path.resolve() / "runs"
    assert paths.docs_dir == tmp_path.resolve() / "docs"
    assert paths.tests_dir == tmp_path.resolve() / "tests"


def test_find_repo_root_raises_when_missing(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    # Walk from a path inside /tmp without pyproject.toml
    with pytest.raises(FileNotFoundError):
        find_repo_root(nested)
