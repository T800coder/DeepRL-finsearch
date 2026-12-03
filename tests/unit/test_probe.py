from pathlib import Path

import pandas as pd

from finrl.probe import _run, run_probe, summarize_price_frame


def test_run_records_failures_without_raising() -> None:
    def boom() -> dict[str, object]:
        raise RuntimeError("expected failure")

    res = _run("failing_check", boom)
    assert res["ok"] is False
    assert res["check"] == "failing_check"
    assert "RuntimeError: expected failure" in res["error"]


def test_summarize_price_frame_handles_valid_and_empty_data() -> None:
    empty = summarize_price_frame(pd.DataFrame(), "EMPTY.NS")
    assert empty["ok"] is False

    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    df = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [1000, 0, 1200, 1300, 1400],
            "Dividends": [0.0, 0.0, 1.5, 0.0, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=dates,
    )
    summary = summarize_price_frame(df, "TEST.NS")
    assert summary["ok"] is True
    assert summary["rows"] == 5
    assert summary["zero_volume_count"] == 1
    assert summary["dividends_count"] == 1
    assert summary["first_valid_open_date"] == "2020-01-01"


def test_run_probe_offline_writes_json(tmp_path: Path) -> None:
    report = run_probe(out_dir=tmp_path, include_network=False)
    out_file = tmp_path / "probe_python.json"
    assert out_file.is_file()
    assert report["checks"][0]["check"] == "libraries"
    assert report["checks"][0]["ok"] is True
