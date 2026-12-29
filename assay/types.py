"""Column-kind inference.

Kinds drive which statistics are meaningful, so the rules are conservative:

* real booleans and two-value yes/no columns are ``boolean``;
* datetime dtypes, and strings that consistently look like dates, are ``datetime``;
* numeric dtypes are ``numeric``;
* long free-form strings are ``text``;
* everything else is ``categorical``, including identifiers and labels.

Identifier-like and constant columns are reported as flags rather than kinds, so
one column can still be profiled as, for example, a numeric identifier.
"""

from __future__ import annotations

import re
from enum import Enum

import pandas as pd

from .utils import parse_datetimes, safe_nunique

BOOLEAN_VOCABULARY = {"true", "false", "yes", "no", "y", "n", "t", "f"}
BOOLEAN_TRUE_VALUES = frozenset({"true", "yes", "y", "t"})

_DATE_HINT = re.compile(
    r"^\s*("
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r")"
)

_WORD = re.compile(r"\w+", re.UNICODE)


class ColumnKind(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    TEXT = "text"
    EMPTY = "empty"


def infer_kind(series: pd.Series) -> ColumnKind:
    """Infer the most useful kind for a pandas Series."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return ColumnKind.EMPTY

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return ColumnKind.BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return ColumnKind.DATETIME
    if pd.api.types.is_numeric_dtype(dtype):
        return ColumnKind.NUMERIC

    unique = safe_nunique(non_null)
    if _looks_boolean(non_null):
        return ColumnKind.BOOLEAN
    if _looks_datetime(non_null):
        return ColumnKind.DATETIME

    sample = non_null.astype(str)
    lengths = sample.str.len()
    median_length = float(lengths.median()) if len(lengths) else 0.0
    median_words = float(sample.map(lambda value: len(_WORD.findall(value))).median())
    unique_ratio = unique / max(1, len(non_null))
    if unique_ratio > 0.5 and (median_length >= 24.0 or median_words >= 4.0):
        return ColumnKind.TEXT
    return ColumnKind.CATEGORICAL


def _looks_boolean(values: pd.Series) -> bool:
    unique = values.astype(str).str.strip().str.lower().unique()
    return 1 <= len(unique) <= 2 and all(value in BOOLEAN_VOCABULARY for value in unique)


def boolean_labels(series: pd.Series) -> pd.Series:
    """Normalise a boolean column to ``"true"``/``"false"`` strings (non-null)."""
    normalised = series.dropna().astype(str).str.strip().str.lower()
    return normalised.map(lambda value: "true" if value in BOOLEAN_TRUE_VALUES else "false")


def _looks_datetime(values: pd.Series) -> bool:
    sample = values.astype(str).head(200)
    if len(sample) == 0:
        return False
    hint_matches = sample.str.match(_DATE_HINT).mean()
    if hint_matches < 0.9:
        return False
    parsed = parse_datetimes(sample)
    return len(parsed) / len(sample) >= 0.95
