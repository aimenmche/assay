"""Tests for the command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from assay.cli import EXIT_MAJOR_DRIFT, main


@pytest.fixture()
def csv_path(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "id": np.arange(120),
            "value": rng.normal(50.0, 5.0, 120),
            "label": rng.choice(["x", "y"], 120),
        }
    )
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return path


def test_profile_writes_both_reports(
    csv_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    code = main(["profile", str(csv_path), "--out-dir", str(out)])
    assert code == 0
    assert (out / "data-profile.html").exists()
    assert (out / "data-profile.json").exists()
    captured = capsys.readouterr().out
    assert "120 rows x 3 columns" in captured
    assert "wrote" in captured


def test_profile_no_html(csv_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = main(["profile", str(csv_path), "--out-dir", str(out), "--no-html"])
    assert code == 0
    assert not (out / "data-profile.html").exists()
    assert (out / "data-profile.json").exists()


def test_profile_explicit_paths(csv_path: Path, tmp_path: Path) -> None:
    html = tmp_path / "custom" / "report.html"
    payload = tmp_path / "custom" / "report.json"
    code = main(
        [
            "profile",
            str(csv_path),
            "--html",
            str(html),
            "--json",
            str(payload),
            "--quiet",
        ]
    )
    assert code == 0
    assert html.exists()
    assert payload.exists()


def test_profile_name_changes_stem(csv_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = main(
        ["profile", str(csv_path), "--name", "My Data", "--out-dir", str(out), "--quiet"]
    )
    assert code == 0
    assert (out / "my-data-profile.html").exists()


def test_schema_prints_json(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["schema", str(csv_path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 120
    assert [column["name"] for column in payload["columns"]] == ["id", "value", "label"]
    kinds = {column["name"]: column["kind"] for column in payload["columns"]}
    assert kinds["value"] == "numeric"
    assert kinds["label"] == "categorical"


def test_schema_writes_file(csv_path: Path, tmp_path: Path) -> None:
    target = tmp_path / "schema.json"
    code = main(["schema", str(csv_path), "--json", str(target)])
    assert code == 0
    assert json.loads(target.read_text(encoding="utf-8"))["rows"] == 120


def test_compare_stable_exits_zero(csv_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = main(
        ["compare", str(csv_path), str(csv_path), "--out-dir", str(out), "--quiet"]
    )
    assert code == 0
    assert (out / "data-vs-data-drift.html").exists()


def test_compare_major_exits_three(tmp_path: Path) -> None:
    reference = tmp_path / "before.csv"
    current = tmp_path / "after.csv"
    pd.DataFrame({"value": np.arange(100.0)}).to_csv(reference, index=False)
    pd.DataFrame({"value": np.arange(100.0) + 500.0}).to_csv(current, index=False)
    out = tmp_path / "out"
    code = main(
        [
            "compare",
            str(reference),
            str(current),
            "--out-dir",
            str(out),
            "--quiet",
        ]
    )
    assert code == EXIT_MAJOR_DRIFT
    assert (out / "before-vs-after-drift.json").exists()


def test_compare_fail_on_never(tmp_path: Path) -> None:
    reference = tmp_path / "before.csv"
    current = tmp_path / "after.csv"
    pd.DataFrame({"value": np.arange(100.0)}).to_csv(reference, index=False)
    pd.DataFrame({"value": np.arange(100.0) + 500.0}).to_csv(current, index=False)
    code = main(
        [
            "compare",
            str(reference),
            str(current),
            "--out-dir",
            str(tmp_path / "out"),
            "--fail-on",
            "never",
            "--quiet",
        ]
    )
    assert code == 0


def test_missing_file_reports_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["profile", str(tmp_path / "nope.csv")])
    assert code == 1
    assert "no such file" in capsys.readouterr().err


def test_unsupported_extension_reports_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "data.xlsx"
    path.write_text("x", encoding="utf-8")
    code = main(["profile", str(path)])
    assert code == 1
    assert "unsupported file type" in capsys.readouterr().err


def test_version_flag() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
