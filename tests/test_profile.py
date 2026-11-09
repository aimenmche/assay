"""Tests for dataset profiling."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from assay.profile import (
    BooleanStats,
    CategoricalStats,
    DatetimeStats,
    NumericStats,
    TextStats,
    describe_profile,
    profile_frame,
)
from assay.types import ColumnKind


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    amount = rng.normal(100.0, 15.0, 200)
    return pd.DataFrame(
        {
            "id": np.arange(200),
            "amount": amount,
            "amount_copy": amount * 2.0 + 3.0,
            "rate": rng.normal(0.0, 1.0, 200),
            "segment": rng.choice(["a", "b", "c"], 200),
            "active": rng.choice([True, False], 200),
        }
    )


def test_dataset_dimensions(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame, name="demo", source="demo.csv")
    assert profile.name == "demo"
    assert profile.source == "demo.csv"
    assert profile.rows == 200
    assert profile.column_count == 6
    assert len(profile.columns) == 6
    assert profile.dataset.rows == 200
    assert profile.dataset.columns == 6
    assert profile.dataset.missing_cells == 0


def test_column_kinds(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame)
    kinds = {column.name: column.kind for column in profile.columns}
    assert kinds["amount"] == ColumnKind.NUMERIC.value
    assert kinds["segment"] == ColumnKind.CATEGORICAL.value
    assert kinds["active"] == ColumnKind.BOOLEAN.value
    assert profile.dataset.kind_counts["numeric"] == 4
    assert profile.dataset.kind_counts["categorical"] == 1
    assert profile.dataset.kind_counts["boolean"] == 1


def test_identifier_is_flagged_and_excluded(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame)
    id_column = next(column for column in profile.columns if column.name == "id")
    assert "identifier" in id_column.flags
    assert "id" not in profile.correlation_names
    for association in profile.numeric_associations:
        assert "id" not in {association.left, association.right}


def test_perfect_numeric_association_ranks_first(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame)
    assert profile.numeric_associations
    top = profile.numeric_associations[0]
    assert {top.left, top.right} == {"amount", "amount_copy"}
    assert top.pearson_r == pytest.approx(1.0, abs=1e-9)
    assert top.pearson_p is not None
    assert top.pearson_p < 1e-9
    assert top.n == 200


def test_correlation_matrix(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame)
    names = profile.correlation_names
    assert 2 <= len(names) <= 10
    assert len(profile.correlation_matrix) == len(names)
    for index, row in enumerate(profile.correlation_matrix):
        assert len(row) == len(names)
        assert row[index] == 1.0
    lookup = {name: position for position, name in enumerate(names)}
    if "amount" in lookup and "amount_copy" in lookup:
        value = profile.correlation_matrix[lookup["amount"]][lookup["amount_copy"]]
        assert value == pytest.approx(1.0, abs=1e-9)


def test_categorical_and_mixed_associations(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame)
    assert profile.categorical_associations
    pair = profile.categorical_associations[0]
    assert {pair.left, pair.right} == {"segment", "active"}
    assert 0.0 <= pair.cramers_v <= 1.0
    assert profile.mixed_associations
    assert all(item.groups >= 2 for item in profile.mixed_associations)
    assert all(0.0 <= item.eta_squared <= 1.0 for item in profile.mixed_associations)


def test_quality_score_for_clean_data(frame: pd.DataFrame) -> None:
    profile = profile_frame(frame)
    assert profile.quality.score == 98
    labels = [item.label for item in profile.quality.deductions]
    assert labels == ["Identifier-like columns"]


def test_missing_and_duplicate_deductions() -> None:
    data = pd.DataFrame({"a": [1.0, 1.0, None], "b": ["x", "x", "y"]})
    profile = profile_frame(data)
    assert profile.dataset.duplicate_rows == 1
    assert profile.dataset.missing_cells == 1
    labels = [item.label for item in profile.quality.deductions]
    assert "Missing cells" in labels
    assert "Duplicate rows" in labels
    assert profile.quality.score < 100


def test_small_deduction_still_prevents_a_perfect_score() -> None:
    # One missing cell in 400 carries 0.1 points: it rounds away, but a perfect
    # 100 must mean "no deductions at all".
    data = pd.DataFrame(
        {"a": [None, *range(1, 200)], "b": range(200)}
    )
    profile = profile_frame(data)
    assert profile.quality.deductions
    assert profile.quality.score == 99


def test_constant_column_flag() -> None:
    profile = profile_frame(pd.DataFrame({"a": [1, 1, 1], "b": ["x", "y", "z"]}))
    column = next(item for item in profile.columns if item.name == "a")
    assert "constant" in column.flags
    assert "Constant columns" in [item.label for item in profile.quality.deductions]


def test_empty_column_flag() -> None:
    profile = profile_frame(
        pd.DataFrame({"a": [None, None, None], "b": [1, 2, 3]})
    )
    column = next(item for item in profile.columns if item.name == "a")
    assert "empty" in column.flags
    assert column.stats is None
    assert "Empty columns" in [item.label for item in profile.quality.deductions]


def test_mostly_missing_flag() -> None:
    data = pd.DataFrame(
        {"a": [1.0, None, None, None, None], "b": [1, 2, 3, 4, 5]}
    )
    profile = profile_frame(data)
    column = next(item for item in profile.columns if item.name == "a")
    assert "mostly_missing" in column.flags


def test_high_cardinality_flag() -> None:
    values = [f"v{index}" for index in range(80)] + [
        f"v{index}" for index in range(20)
    ]
    data = pd.DataFrame({"a": values, "b": np.arange(100)})
    profile = profile_frame(data)
    column = next(item for item in profile.columns if item.name == "a")
    assert "high_cardinality" in column.flags
    assert "High-cardinality categories" in [
        item.label for item in profile.quality.deductions
    ]


def test_numeric_stats() -> None:
    profile = profile_frame(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]}))
    stats = profile.columns[0].stats
    assert isinstance(stats, NumericStats)
    assert stats.mean == pytest.approx(22.0)
    assert stats.minimum == 1.0
    assert stats.maximum == 100.0
    assert stats.median == 3.0
    assert stats.outliers >= 1
    assert sum(stats.histogram_counts) == 5
    assert len(stats.histogram_edges) == len(stats.histogram_counts) + 1


def test_numeric_stats_with_non_finite_values() -> None:
    profile = profile_frame(
        pd.DataFrame({"x": [1.0, 2.0, math.inf, -math.inf, float("nan"), 3.0]})
    )
    stats = profile.columns[0].stats
    assert isinstance(stats, NumericStats)
    assert stats.infinite == 2
    assert stats.mean == pytest.approx(2.0)
    assert stats.maximum == 3.0


def test_numeric_histogram_counts_are_finite() -> None:
    profile = profile_frame(pd.DataFrame({"x": np.arange(100.0)}))
    stats = profile.columns[0].stats
    assert isinstance(stats, NumericStats)
    assert all(isinstance(count, int) for count in stats.histogram_counts)
    assert all(math.isfinite(edge) for edge in stats.histogram_edges)


def test_categorical_stats() -> None:
    profile = profile_frame(
        pd.DataFrame({"c": ["a", "a", "a", "b", "c", None]})
    )
    stats = profile.columns[0].stats
    assert isinstance(stats, CategoricalStats)
    assert stats.mode == "a"
    assert stats.mode_share == pytest.approx(0.6)
    assert stats.top[0]["value"] == "a"
    assert stats.top[0]["count"] == 3


def test_text_stats() -> None:
    words = [
        f"the quick brown fox jumps over the lazy dog number {index}"
        for index in range(20)
    ]
    profile = profile_frame(pd.DataFrame({"text": words}))
    stats = profile.columns[0].stats
    assert isinstance(stats, TextStats)
    assert stats.mean_words > 0
    assert stats.top_words
    assert stats.top_words[0]["count"] == 40


def test_datetime_stats() -> None:
    values = pd.to_datetime(pd.Series(["2024-01-01", "2024-01-02", "2024-01-03"]))
    profile = profile_frame(pd.DataFrame({"when": values}))
    stats = profile.columns[0].stats
    assert isinstance(stats, DatetimeStats)
    assert stats.minimum is not None and stats.minimum.startswith("2024-01-01")
    assert stats.span_days == pytest.approx(2.0)
    assert stats.granularity == "daily"


def test_boolean_stats() -> None:
    profile = profile_frame(
        pd.DataFrame({"flag": ["yes", "no", "yes", "yes"]})
    )
    stats = profile.columns[0].stats
    assert isinstance(stats, BooleanStats)
    assert stats.true_count == 3
    assert stats.false_count == 1
    assert stats.true_ratio == pytest.approx(0.75)


def test_preview_is_limited_and_truncated() -> None:
    long_value = "x" * 120
    data = pd.DataFrame({"a": range(20), "b": [long_value] * 20})
    profile = profile_frame(data)
    assert len(profile.preview) == 8
    assert len(profile.preview[0]["b"]) == 48
    assert profile.preview[0]["b"].endswith("…")


def test_to_dict_is_json_serialisable(frame: pd.DataFrame) -> None:
    payload = profile_frame(frame).to_dict()
    text = json.dumps(payload, allow_nan=False)
    assert "columns" in payload
    assert "associations" in payload
    assert json.loads(text)["rows"] == 200


def test_sampling_note_for_large_input() -> None:
    data = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) * 2.0})
    profile = profile_frame(data, max_association_rows=10)
    assert any("deterministic sample of 10" in note for note in profile.notes)


def test_describe_profile(frame: pd.DataFrame) -> None:
    text = describe_profile(profile_frame(frame, name="demo"))
    assert text.startswith("demo: 200 rows x 6 columns")
    assert "quality" in text


def test_profile_rejects_empty_frame() -> None:
    with pytest.raises(ValueError):
        profile_frame(pd.DataFrame({"a": []}))
    with pytest.raises(ValueError):
        profile_frame(pd.DataFrame(index=[0, 1]))


def test_profile_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError):
        profile_frame([1, 2, 3])  # type: ignore[arg-type]


def test_report_writing(frame: pd.DataFrame, tmp_path) -> None:
    profile = profile_frame(frame, name="demo")
    html_path = profile.to_html(tmp_path / "report.html")
    json_path = profile.to_json(tmp_path / "report.json")
    assert html_path.exists()
    assert json_path.exists()
    assert "<html" in html_path.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["rows"] == 200
