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
