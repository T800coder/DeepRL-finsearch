"""Unit tests ensuring automated report generation and README guard never drift."""

from __future__ import annotations

from pathlib import Path

import pytest

from finrl.report.generate import (
    generate_report,
    update_readme_generated_block,
    verify_readme_matches_runs,
)


def test_generate_report_fails_when_runs_missing(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='finsearch-drl'\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        generate_report(root=tmp_path, update_readme=False)


def test_verify_readme_matches_runs_detects_tampering(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# FinSearch\n", encoding="utf-8")
    block = "## Results\n- Sharpe: 0.42"

    update_readme_generated_block(readme, block)
    verify_readme_matches_runs(readme, block)

    # Hand-edited unbacked number must trigger failure
    readme.write_text(readme.read_text(encoding="utf-8").replace("0.42", "9.99"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match saved runs"):
        verify_readme_matches_runs(readme, block)


def test_verify_only_mode_passes_on_clean_repo_and_detects_drift(tmp_path: Path) -> None:
    import shutil

    from finrl.config import load_paths

    real_runs = load_paths().runs_dir
    if not (real_runs / "p4" / "agent_evaluation.json").is_file():
        pytest.skip("Requires saved P1-P4 runs")

    (tmp_path / "pyproject.toml").write_text("[project]\nname='finsearch-drl'\n", encoding="utf-8")
    shutil.copytree(real_runs, tmp_path / "runs")
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("# FinSearch\n", encoding="utf-8")

    generate_report(root=tmp_path, update_readme=True)
    generate_report(root=tmp_path, update_readme=False)

    # Mutate generated number in docs/results.md -> verify_only must fail loudly
    res_page = tmp_path / "docs" / "results.md"
    res_page.write_text(res_page.read_text("utf-8") + "\nTampered line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="results.md does not match saved runs"):
        generate_report(root=tmp_path, update_readme=False)
