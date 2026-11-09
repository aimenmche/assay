"""Tests for column-kind inference."""

from __future__ import annotations

import pandas as pd
import pytest
from assay.types import ColumnKind, infer_kind


def test_numeric_dtypes() -> None:
    assert infer_kind(pd.Series([1, 2, 3])) is ColumnKind.NUMERIC
    assert infer_kind(pd.Series([1.5, 2.5, 3.5])) is ColumnKind.NUMERIC


def test_boolean_dtype() -> None:
    assert infer_kind(pd.Series([True, False, True])) is ColumnKind.BOOLEAN


def test_boolean_vocabulary() -> None:
    assert infer_kind(pd.Series(["yes", "no", "yes"])) is ColumnKind.BOOLEAN
    assert infer_kind(pd.Series(["TRUE", "FALSE"])) is ColumnKind.BOOLEAN


def test_single_value_boolean_vocabulary() -> None:
    assert infer_kind(pd.Series(["yes", "yes"])) is ColumnKind.BOOLEAN


def test_non_boolean_words_are_not_boolean() -> None:
    assert infer_kind(pd.Series(["maybe", "sometimes"])) is ColumnKind.CATEGORICAL


def test_datetime_dtype() -> None:
    series = pd.to_datetime(pd.Series(["2024-01-01", "2024-02-01"]))
    assert infer_kind(series) is ColumnKind.DATETIME


def test_datetime_strings() -> None:
    series = pd.Series(["2024-01-01", "2024-02-01", "2024-03-01"])
    assert infer_kind(series) is ColumnKind.DATETIME


def test_datetime_strings_with_time() -> None:
    series = pd.Series(["2024-01-01 10:30", "2024-01-02 11:45"])
    assert infer_kind(series) is ColumnKind.DATETIME


def test_low_cardinality_strings_are_categorical() -> None:
    assert infer_kind(pd.Series(["a", "b", "a", "c"])) is ColumnKind.CATEGORICAL


def test_long_unique_strings_are_text() -> None:
    series = pd.Series(
        [
            f"This is a reasonably long sentence number {index} with several words"
            for index in range(20)
        ]
    )
    assert infer_kind(series) is ColumnKind.TEXT


def test_short_unique_strings_are_categorical() -> None:
    series = pd.Series([f"tag-{index}" for index in range(20)])
    assert infer_kind(series) is ColumnKind.CATEGORICAL


def test_all_missing_is_empty() -> None:
    assert infer_kind(pd.Series([None, None], dtype=object)) is ColumnKind.EMPTY


def test_empty_object_series() -> None:
    assert infer_kind(pd.Series([], dtype=object)) is ColumnKind.EMPTY


def test_numeric_with_missing_values() -> None:
    assert infer_kind(pd.Series([1.0, None, 3.0])) is ColumnKind.NUMERIC


@pytest.mark.parametrize("kind", list(ColumnKind))
def test_kind_values_are_stable_strings(kind: ColumnKind) -> None:
    assert isinstance(kind.value, str)
    assert kind.value == kind.value.lower()
