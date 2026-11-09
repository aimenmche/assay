"""Tests for drift detection."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from assay.drift import compare_frames, describe_drift


@pytest.fixture()
def reference() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "amount": rng.normal(100.0, 10.0, 400),
            "segment": rng.choice(["a", "b", "c"], 400),
            "flag": rng.choice([True, False], 400),
        }
    )


def test_identical_frames_are_stable(reference: pd.DataFrame) -> None:
    report = compare_frames(reference, reference.copy())
    assert report.overall == "stable"
    assert report.drifted_columns == 0
    assert report.watched_columns == 0
    assert all(column.status == "stable" for column in report.columns)
    assert report.schema.added == []
    assert report.schema.removed == []
    assert report.schema.type_changed == []


def test_numeric_shift_is_detected(reference: pd.DataFrame) -> None:
    current = reference.copy()
    current["amount"] = current["amount"] + 50.0
    report = compare_frames(reference, current)
    column = next(item for item in report.columns if item.name == "amount")
    assert column.status == "drifted"
    assert column.metrics["psi"] > 0.25
    assert column.metrics["ks_p_value"] < 0.01
    assert column.metrics["mean_shift_ratio"] == pytest.approx(0.5, abs=0.05)
    assert report.overall == "major"
    assert column.distribution is not None
    assert column.distribution.kind == "numeric"


def test_categorical_flip_is_detected(reference: pd.DataFrame) -> None:
    current = reference.copy()
    current["segment"] = np.where(
        np.arange(len(current)) % 2 == 0, "a", "b"
    )
    report = compare_frames(reference, current)
    column = next(item for item in report.columns if item.name == "segment")
    assert column.status == "drifted"
    assert column.metrics["psi"] > 0.25
    assert column.distribution is not None
    assert column.distribution.kind == "categorical"


def test_boolean_shift_is_detected(reference: pd.DataFrame) -> None:
    current = reference.copy()
    current["flag"] = True
    report = compare_frames(reference, current)
    column = next(item for item in report.columns if item.name == "flag")
    assert column.status == "drifted"


def test_missing_surge_escalates_status(reference: pd.DataFrame) -> None:
    current = reference.copy()
    current.loc[:239, "amount"] = np.nan
    report = compare_frames(reference, current)
    column = next(item for item in report.columns if item.name == "amount")
    assert column.status == "drifted"
    assert column.metrics["missing_delta"] == pytest.approx(0.6)
    assert "Missing rate rose" in column.detail


def test_removed_and_added_columns_make_verdict_major(reference: pd.DataFrame) -> None:
    current = reference.drop(columns=["segment"]).assign(extra="x")
    report = compare_frames(reference, current)
    assert report.schema.removed == ["segment"]
    assert report.schema.added == ["extra"]
    assert report.overall == "major"


def test_added_column_alone_is_moderate(reference: pd.DataFrame) -> None:
    current = reference.assign(extra=0)
    report = compare_frames(reference, current)
    assert report.schema.added == ["extra"]
    assert report.drifted_columns == 0
    assert report.overall == "moderate"


def test_type_change_is_reported() -> None:
    reference = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    current = pd.DataFrame({"a": ["x", "y", "z", "w"]})
    report = compare_frames(reference, current)
    assert report.schema.type_changed == [
        {"column": "a", "reference_kind": "numeric", "current_kind": "categorical"}
    ]
    column = report.columns[0]
    assert column.status == "type_changed"
    assert column.distribution is None
    assert report.overall == "major"


def test_both_empty_columns_are_stable() -> None:
    reference = pd.DataFrame({"a": [None, None, None], "b": [1, 2, 3]})
    current = pd.DataFrame({"a": [None, None, None], "b": [1, 2, 3]})
    report = compare_frames(reference, current)
    column = next(item for item in report.columns if item.name == "a")
    assert column.status == "stable"
    assert column.distribution is None


def test_datetime_drift() -> None:
    reference = pd.DataFrame(
        {"when": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])}
    )
    current = pd.DataFrame(
        {"when": pd.to_datetime(["2025-06-01", "2025-06-02", "2025-06-03"])}
    )
    report = compare_frames(reference, current)
    column = report.columns[0]
    assert column.status == "drifted"
    assert column.distribution is not None
    assert column.distribution.kind == "datetime"
    assert column.distribution.labels[0].startswith("2024-01-01")


def test_text_length_drift() -> None:
    reference = pd.DataFrame(
        {
            "text": [
                f"short sentence number {index} with a few words"
                for index in range(60)
            ]
        }
    )
    current = pd.DataFrame(
        {
            "text": [
                f"a much longer sentence number {index} " + "padding " * 30
                for index in range(60)
            ]
        }
    )
    report = compare_frames(reference, current)
    column = report.columns[0]
    assert column.kind == "text"
    assert column.status == "drifted"
    assert "Text length KS" in column.detail


def test_constant_numeric_columns_are_comparable() -> None:
    reference = pd.DataFrame({"a": [5.0, 5.0, 5.0, 5.0]})
    current = pd.DataFrame({"a": [5.0, 5.0, 5.0, 5.0]})
    report = compare_frames(reference, current)
    assert report.columns[0].status == "stable"


def test_constant_reference_falls_back_to_equal_width_bins() -> None:
    reference = pd.DataFrame({"a": [2007.0, 2007.0, 2007.0, 2007.0]})
    current = pd.DataFrame({"a": [2009.0, 2009.0, 2009.0, 2009.0]})
    report = compare_frames(reference, current)
    column = report.columns[0]
    assert column.status == "drifted"
    assert column.metrics["psi"] > 0.25
    assert column.distribution is not None
    assert len(column.distribution.reference) == 10
    assert column.distribution.reference[0] == 1.0
    assert column.distribution.current[-1] == 1.0


def test_category_limit_buckets_the_rest() -> None:
    reference = pd.DataFrame({"c": [f"c{index % 40}" for index in range(400)]})
    current = pd.DataFrame({"c": [f"c{index % 40}" for index in range(400)]})
    report = compare_frames(reference, current)
    distribution = report.columns[0].distribution
    assert distribution is not None
    assert distribution.labels[-1] == "other"
    assert len(distribution.labels) == 31


def test_names_are_recorded(reference: pd.DataFrame) -> None:
    report = compare_frames(reference, reference, reference_name="before", current_name="after")
    assert report.reference_name == "before"
    assert report.current_name == "after"
    assert report.reference_rows == 400
    assert report.current_rows == 400


def test_to_dict_and_files(reference: pd.DataFrame, tmp_path) -> None:
    current = reference.copy()
    current["amount"] = current["amount"] + 50.0
    report = compare_frames(reference, current)
    payload = report.to_dict()
    json.dumps(payload, allow_nan=False)
    html_path = report.to_html(tmp_path / "drift.html")
    json_path = report.to_json(tmp_path / "drift.json")
    assert "<svg" in html_path.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["overall"] == "major"


def test_describe_drift(reference: pd.DataFrame) -> None:
    text = describe_drift(compare_frames(reference, reference, reference_name="a", current_name="b"))
    assert text.startswith("a -> b: stable drift")
    assert "0 drifted" in text


def test_compare_rejects_empty_frames(reference: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        compare_frames(reference.iloc[0:0], reference)
    with pytest.raises(ValueError):
        compare_frames(pd.DataFrame(index=[0]), reference)


def test_compare_rejects_non_dataframes(reference: pd.DataFrame) -> None:
    with pytest.raises(TypeError):
        compare_frames(reference, [1, 2, 3])  # type: ignore[arg-type]
