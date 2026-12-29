"""Dataset profiling.

``profile_frame`` is the entry point: it infers column kinds, computes
descriptive statistics, ranks associations and grades data quality. Every value
is derived from the frame that was passed in; nothing is imputed or invented.

Design notes
------------
* Numeric statistics ignore non-finite values and report how many were skipped.
* Associations use pairwise-complete observations and are computed on a
  deterministic sample for very large frames (recorded in ``Profile.notes``).
* Categorical tests use the most frequent categories plus an ``other`` bucket so
  that a free-text column cannot explode the contingency table.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import stats
from .types import BOOLEAN_TRUE_VALUES, ColumnKind, infer_kind
from .utils import (
    epoch_seconds,
    format_number,
    is_missing,
    parse_datetimes,
    safe_duplicated_rows,
    safe_float,
    safe_nunique,
    to_builtin,
    truncate,
    unique_string_names,
)
from .version import __version__

MAX_ASSOCIATION_ROWS = 20_000
MAX_NUMERIC_COLUMNS = 30
MAX_CATEGORICAL_COLUMNS = 25
MAX_PAIRS = 25
CATEGORY_BUCKETS = 20


# --------------------------------------------------------------------- models
@dataclass
class NumericStats:
    mean: float | None
    std: float | None
    minimum: float | None
    p25: float | None
    median: float | None
    p75: float | None
    maximum: float | None
    skew: float | None
    kurtosis: float | None
    zeros: int
    negatives: int
    infinite: int
    outliers: int
    outlier_ratio: float
    histogram_edges: list[float]
    histogram_counts: list[int]


@dataclass
class CategoricalStats:
    mode: str | None
    mode_share: float
    entropy_bits: float
    rare_categories: int
    top: list[dict[str, Any]]


@dataclass
class TextStats:
    median_length: float
    mean_length: float
    maximum_length: int
    mean_words: float
    top_words: list[dict[str, Any]]
    histogram_edges: list[float]
    histogram_counts: list[int]


@dataclass
class DatetimeStats:
    minimum: str | None
    maximum: str | None
    span_days: float | None
    median_interval_seconds: float | None
    granularity: str
    duplicate_ratio: float
    histogram_edges: list[str]
    histogram_counts: list[int]


@dataclass
class BooleanStats:
    true_count: int
    false_count: int
    true_ratio: float


@dataclass
class ColumnProfile:
    name: str
    kind: str
    dtype: str
    non_null: int
    missing: int
    missing_ratio: float
    unique: int
    unique_ratio: float
    flags: list[str]
    stats: NumericStats | CategoricalStats | TextStats | DatetimeStats | BooleanStats | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stats"] = asdict(self.stats) if self.stats is not None else None
        return to_builtin(payload)


@dataclass
class DatasetInfo:
    rows: int
    columns: int
    memory_bytes: int
    duplicate_rows: int
    duplicate_ratio: float
    missing_cells: int
    missing_ratio: float
    kind_counts: dict[str, int]


@dataclass
class QualityDeduction:
    label: str
    points: float
    detail: str


@dataclass
class QualityReport:
    score: int
    deductions: list[QualityDeduction]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "deductions": [asdict(item) for item in self.deductions],
        }


@dataclass
class NumericAssociation:
    left: str
    right: str
    pearson_r: float | None
    pearson_p: float | None
    spearman_r: float | None
    spearman_p: float | None
    n: int


@dataclass
class CategoricalAssociation:
    left: str
    right: str
    cramers_v: float
    p_value: float
    dof: int


@dataclass
class MixedAssociation:
    numeric: str
    categorical: str
    eta_squared: float
    p_value: float
    groups: int


@dataclass
class Profile:
    name: str
    source: str | None
    rows: int
    column_count: int
    generated_at: str
    version: str
    options: dict[str, Any]
    dataset: DatasetInfo
    quality: QualityReport
    columns: list[ColumnProfile]
    numeric_associations: list[NumericAssociation]
    categorical_associations: list[CategoricalAssociation]
    mixed_associations: list[MixedAssociation]
    preview: list[dict[str, str]]
    correlation_names: list[str] = field(default_factory=list)
    correlation_matrix: list[list[float | None]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_builtin(
            {
                "name": self.name,
                "source": self.source,
                "rows": self.rows,
                "columns": self.column_count,
                "generated_at": self.generated_at,
                "version": self.version,
                "options": self.options,
                "dataset": asdict(self.dataset),
                "quality": self.quality.to_dict(),
                "schema": [column.to_dict() for column in self.columns],
                "associations": {
                    "numeric": [asdict(item) for item in self.numeric_associations],
                    "categorical": [asdict(item) for item in self.categorical_associations],
                    "mixed": [asdict(item) for item in self.mixed_associations],
                },
                "preview": self.preview,
                "correlations": {
                    "names": self.correlation_names,
                    "matrix": self.correlation_matrix,
                },
                "notes": self.notes,
            }
        )

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def to_html(self, path: str | Path) -> Path:
        from .report.html import render_profile

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_profile(self), encoding="utf-8")
        return path


# ------------------------------------------------------------------- profiling
def profile_frame(
    frame: pd.DataFrame,
    *,
    name: str | None = None,
    source: str | None = None,
    seed: int = 0,
    top_k: int = 8,
    max_association_rows: int = MAX_ASSOCIATION_ROWS,
    max_pairs: int = MAX_PAIRS,
) -> Profile:
    """Profile a DataFrame and return a :class:`Profile`."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("profile_frame expects a pandas DataFrame")
    if frame.shape[1] == 0:
        raise ValueError("dataset has no columns")
    if len(frame) == 0:
        raise ValueError("dataset has no rows")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")

    # Work on unique string labels so non-string or duplicate labels never make
    # ``frame[name]`` return a DataFrame or miss association lookups.
    frame = frame.set_axis(unique_string_names(frame.columns), axis=1)

    notes: list[str] = []
    dataset_name = name or (Path(source).stem if source else "dataset")

    missing_cells = int(frame.isna().sum().sum())
    duplicate_rows = safe_duplicated_rows(frame)
    dataset = DatasetInfo(
        rows=len(frame),
        columns=int(frame.shape[1]),
        memory_bytes=int(frame.memory_usage(deep=True).sum()),
        duplicate_rows=duplicate_rows,
        duplicate_ratio=duplicate_rows / len(frame),
        missing_cells=missing_cells,
        missing_ratio=missing_cells / max(1, frame.size),
        kind_counts={},
    )

    columns: list[ColumnProfile] = []
    for column_name in frame.columns:
        columns.append(_profile_column(frame[column_name], column_name))

    kind_counts: dict[str, int] = {}
    for column in columns:
        kind_counts[column.kind] = kind_counts.get(column.kind, 0) + 1
    dataset.kind_counts = dict(sorted(kind_counts.items()))

    quality = _quality_report(dataset, columns)

    association_frame = frame
    if len(frame) > max_association_rows:
        association_frame = frame.sample(n=max_association_rows, random_state=seed)
        notes.append(
            f"Associations were computed on a deterministic sample of "
            f"{max_association_rows:,} of {len(frame):,} rows."
        )

    numeric_columns = [
        column.name
        for column in columns
        if column.kind == ColumnKind.NUMERIC and "constant" not in column.flags
        and "identifier" not in column.flags
    ]
    categorical_columns = [
        column.name
        for column in columns
        if column.kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN)
        and "constant" not in column.flags
        and "identifier" not in column.flags
    ]
    if len(numeric_columns) > MAX_NUMERIC_COLUMNS:
        numeric_columns = _highest_variance(association_frame, numeric_columns)[:MAX_NUMERIC_COLUMNS]
        notes.append(
            f"Numeric associations were limited to the {MAX_NUMERIC_COLUMNS} "
            "highest-variance columns."
        )
    if len(categorical_columns) > MAX_CATEGORICAL_COLUMNS:
        categorical_columns = _highest_cardinality(association_frame, categorical_columns)[
            :MAX_CATEGORICAL_COLUMNS
        ]
        notes.append(
            f"Categorical associations were limited to the {MAX_CATEGORICAL_COLUMNS} "
            "highest-cardinality columns."
        )

    numeric_associations = _numeric_associations(association_frame, numeric_columns, max_pairs)
    categorical_associations = _categorical_associations(
        association_frame, categorical_columns, max_pairs
    )
    if categorical_columns:
        notes.append(
            f"Categorical tests group all but the {CATEGORY_BUCKETS} most frequent "
            "categories of each column into an 'other' bucket."
        )
    mixed_associations = _mixed_associations(
        association_frame, numeric_columns, categorical_columns, max_pairs
    )

    heatmap_columns = _highest_variance(association_frame, numeric_columns)[:10]
    correlation_names, correlation_matrix = _correlation_matrix(association_frame, heatmap_columns)

    preview = _preview(frame, rows=top_k)

    return Profile(
        name=dataset_name,
        source=source,
        rows=len(frame),
        column_count=frame.shape[1],
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        version=__version__,
        options={
            "seed": seed,
            "top_k": top_k,
            "max_association_rows": max_association_rows,
            "max_pairs": max_pairs,
        },
        dataset=dataset,
        quality=quality,
        columns=columns,
        numeric_associations=numeric_associations,
        categorical_associations=categorical_associations,
        mixed_associations=mixed_associations,
        preview=preview,
        correlation_names=correlation_names,
        correlation_matrix=correlation_matrix,
        notes=notes,
    )


# ------------------------------------------------------------- column profiling
def _profile_column(series: pd.Series, name: str) -> ColumnProfile:
    kind = infer_kind(series)
    non_null = int(series.notna().sum())
    missing = int(series.isna().sum())
    unique = safe_nunique(series) if non_null else 0
    unique_ratio = unique / non_null if non_null else 0.0

    flags: list[str] = []
    if non_null > 0 and unique <= 1:
        flags.append("constant")
    if non_null == 0:
        flags.append("empty")
    if missing / max(1, len(series)) >= 0.5 and missing > 0:
        flags.append("mostly_missing")
    if (
        non_null >= 20
        and unique == non_null
        and (
            kind == ColumnKind.CATEGORICAL
            or (kind == ColumnKind.NUMERIC and _identifier_name(name))
        )
    ):
        flags.append("identifier")
    if (
        kind == ColumnKind.CATEGORICAL
        and unique > 50
        and unique_ratio > 0.5
    ):
        flags.append("high_cardinality")

    column_stats: (
        NumericStats | CategoricalStats | TextStats | DatetimeStats | BooleanStats | None
    ) = None
    if kind == ColumnKind.NUMERIC:
        column_stats = _numeric_stats(series)
    elif kind == ColumnKind.CATEGORICAL:
        column_stats = _categorical_stats(series)
    elif kind == ColumnKind.TEXT:
        column_stats = _text_stats(series)
    elif kind == ColumnKind.DATETIME:
        column_stats = _datetime_stats(series)
    elif kind == ColumnKind.BOOLEAN:
        column_stats = _boolean_stats(series)

    return ColumnProfile(
        name=name,
        kind=kind.value,
        dtype=str(series.dtype),
        non_null=non_null,
        missing=missing,
        missing_ratio=missing / max(1, len(series)),
        unique=unique,
        unique_ratio=unique_ratio,
        flags=flags,
        stats=column_stats,
    )


def _numeric_stats(series: pd.Series) -> NumericStats:
    values = series.to_numpy(dtype=float, na_value=np.nan)
    finite = values[np.isfinite(values)]
    infinite = int(np.isinf(values).sum())
    if len(finite) == 0:
        return NumericStats(
            None, None, None, None, None, None, None, None, None,
            0, 0, infinite, 0, 0.0, [], [],
        )
    p25, median, p75 = np.percentile(finite, [25, 50, 75])
    iqr = float(p75 - p25)
    low, high = float(p25 - 1.5 * iqr), float(p75 + 1.5 * iqr)
    outliers = int(((finite < low) | (finite > high)).sum()) if iqr > 0 else 0
    edges, counts = _histogram(finite)
    finite_series = pd.Series(finite)
    return NumericStats(
        mean=safe_float(finite.mean()),
        std=safe_float(finite.std(ddof=1)) if len(finite) > 1 else None,
        minimum=safe_float(finite.min()),
        p25=safe_float(p25),
        median=safe_float(median),
        p75=safe_float(p75),
        maximum=safe_float(finite.max()),
        skew=safe_float(finite_series.skew()) if len(finite) >= 3 else None,
        kurtosis=safe_float(finite_series.kurt()) if len(finite) >= 4 else None,
        zeros=int((finite == 0).sum()),
        negatives=int((finite < 0).sum()),
        infinite=infinite,
        outliers=outliers,
        outlier_ratio=outliers / len(finite),
        histogram_edges=[float(edge) for edge in edges],
        histogram_counts=[int(count) for count in counts],
    )


def _categorical_stats(series: pd.Series) -> CategoricalStats:
    values = series.dropna().astype(str)
    if len(values) == 0:
        return CategoricalStats(None, 0.0, 0.0, 0, [])
    counts = values.value_counts()
    total = int(counts.sum())
    shares = counts / total
    entropy = float(-(shares * np.log2(shares)).sum())
    top = [
        {"value": str(value), "count": int(count), "ratio": float(count / total)}
        for value, count in counts.head(15).items()
    ]
    rare = int((shares < 0.01).sum())
    return CategoricalStats(
        mode=str(counts.index[0]),
        mode_share=float(shares.iloc[0]),
        entropy_bits=entropy,
        rare_categories=rare,
        top=top,
    )


def _text_stats(series: pd.Series) -> TextStats:
    values = series.dropna().astype(str)
    if len(values) == 0:
        return TextStats(0.0, 0.0, 0, 0.0, [], [], [])
    lengths = values.str.len()
    words = values.str.lower().str.findall(r"\w+", flags=0)
    word_counts: dict[str, int] = {}
    total_words = 0
    for tokens in words:
        total_words += len(tokens)
        for token in tokens:
            if len(token) >= 2:
                word_counts[token] = word_counts.get(token, 0) + 1
    top_words = [
        {"value": word, "count": count}
        for word, count in sorted(word_counts.items(), key=lambda item: (-item[1], item[0]))[:15]
    ]
    edges, counts = _histogram(lengths.to_numpy(dtype=float))
    return TextStats(
        median_length=float(lengths.median()),
        mean_length=float(lengths.mean()),
        maximum_length=int(lengths.max()),
        mean_words=total_words / len(values),
        top_words=top_words,
        histogram_edges=[float(edge) for edge in edges],
        histogram_counts=[int(count) for count in counts],
    )


def _datetime_stats(series: pd.Series) -> DatetimeStats:
    values = parse_datetimes(series)
    if len(values) == 0:
        return DatetimeStats(None, None, None, None, "unknown", 0.0, [], [])
    minimum = values.min()
    maximum = values.max()
    span_days = float((maximum - minimum).total_seconds()) / 86400.0
    epochs = epoch_seconds(values)
    edges, counts = _histogram(epochs)
    intervals = np.diff(np.sort(epochs))
    intervals = intervals[intervals > 0]
    median_interval = float(np.median(intervals)) if len(intervals) else None
    duplicate_ratio = float(values.duplicated().mean())
    return DatetimeStats(
        minimum=minimum.isoformat(),
        maximum=maximum.isoformat(),
        span_days=span_days,
        median_interval_seconds=median_interval,
        granularity=_granularity(median_interval),
        duplicate_ratio=duplicate_ratio,
        histogram_edges=[
            pd.to_datetime(edge, unit="s", utc=True).isoformat(timespec="seconds")
            for edge in edges
        ],
        histogram_counts=[int(count) for count in counts],
    )


def _boolean_stats(series: pd.Series) -> BooleanStats:
    values = series.dropna()
    if len(values) == 0:
        return BooleanStats(0, 0, 0.0)
    if pd.api.types.is_bool_dtype(values.dtype):
        as_bool = values.astype(bool)
    else:
        normalised = values.astype(str).str.strip().str.lower()
        as_bool = normalised.isin(BOOLEAN_TRUE_VALUES)
    true_count = int(as_bool.sum())
    total = len(as_bool)
    return BooleanStats(true_count, total - true_count, true_count / total)


# ------------------------------------------------------------------ helpers
def _histogram(values: np.ndarray, bins: int | None = None) -> tuple[list[float], list[int]]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return [], []
    if bins is None:
        bins = min(40, max(5, int(np.ceil(np.log2(max(2, len(values))))) + 1))
    counts, edges = np.histogram(values, bins=bins)
    return [float(edge) for edge in edges], [int(count) for count in counts]


def _granularity(seconds: float | None) -> str:
    if seconds is None:
        return "single value"
    if seconds < 1:
        return "sub-second"
    if seconds <= 60:
        return "per minute"
    if seconds <= 3600:
        return "hourly"
    if seconds <= 86400:
        return "daily"
    if seconds <= 7 * 86400:
        return "weekly"
    if seconds <= 31 * 86400:
        return "monthly"
    if seconds <= 366 * 86400:
        return "yearly"
    return "sparse"


def _highest_variance(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    scores = []
    for column in columns:
        values = frame[column].to_numpy(dtype=float, na_value=np.nan)
        finite = values[np.isfinite(values)]
        scores.append((float(np.var(finite)) if len(finite) > 1 else 0.0, column))
    scores.sort(reverse=True)
    return [column for _, column in scores]


def _highest_cardinality(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    scores = [(safe_nunique(frame[column]), column) for column in columns]
    scores.sort(reverse=True)
    return [column for _, column in scores]


def _finite_pair(frame: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    """Rows where both numeric columns are finite (excludes NaN and +/-inf)."""
    pair = frame[[left, right]]
    left_values = pd.to_numeric(pair[left], errors="coerce").to_numpy(dtype=float)
    right_values = pd.to_numeric(pair[right], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(left_values) & np.isfinite(right_values)
    return pair.loc[mask]


def _correlation_matrix(
    frame: pd.DataFrame, columns: list[str]
) -> tuple[list[str], list[list[float | None]]]:
    if not columns:
        return [], []
    matrix: list[list[float | None]] = []
    for left in columns:
        row: list[float | None] = []
        for right in columns:
            if left == right:
                row.append(1.0)
                continue
            pair = _finite_pair(frame, left, right)
            result = (
                stats.pearson(pair[left].to_numpy(dtype=float), pair[right].to_numpy(dtype=float))
                if len(pair) >= 3
                else None
            )
            row.append(result.coefficient if result is not None else None)
        matrix.append(row)
    return columns, matrix


def _numeric_associations(
    frame: pd.DataFrame, columns: list[str], max_pairs: int
) -> list[NumericAssociation]:
    results: list[NumericAssociation] = []
    for index, left in enumerate(columns):
        for right in columns[index + 1 :]:
            pair = _finite_pair(frame, left, right)
            if len(pair) < 3:
                continue
            pearson = stats.pearson(
                pair[left].to_numpy(dtype=float), pair[right].to_numpy(dtype=float)
            )
            spearman = stats.spearman(
                pair[left].to_numpy(dtype=float), pair[right].to_numpy(dtype=float)
            )
            if pearson is None and spearman is None:
                continue
            results.append(
                NumericAssociation(
                    left=left,
                    right=right,
                    pearson_r=pearson.coefficient if pearson else None,
                    pearson_p=pearson.p_value if pearson else None,
                    spearman_r=spearman.coefficient if spearman else None,
                    spearman_p=spearman.p_value if spearman else None,
                    n=len(pair),
                )
            )
    results.sort(
        key=lambda item: max(abs(item.pearson_r or 0.0), abs(item.spearman_r or 0.0)),
        reverse=True,
    )
    return results[:max_pairs]


def _categorical_associations(
    frame: pd.DataFrame, columns: list[str], max_pairs: int
) -> list[CategoricalAssociation]:
    results: list[CategoricalAssociation] = []
    restricted = {column: _restrict_categories(frame[column]) for column in columns}
    for index, left in enumerate(columns):
        for right in columns[index + 1 :]:
            pair = pd.DataFrame({left: restricted[left], right: restricted[right]}).dropna()
            if len(pair) < 5:
                continue
            table = pd.crosstab(pair[left], pair[right]).to_numpy()
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            value, p_value, dof = stats.cramers_v(table)
            results.append(
                CategoricalAssociation(
                    left=left, right=right, cramers_v=value, p_value=p_value, dof=dof
                )
            )
    results.sort(key=lambda item: item.cramers_v, reverse=True)
    return results[:max_pairs]


def _mixed_associations(
    frame: pd.DataFrame, numeric_columns: list[str], categorical_columns: list[str], max_pairs: int
) -> list[MixedAssociation]:
    results: list[MixedAssociation] = []
    restricted = {column: _restrict_categories(frame[column]) for column in categorical_columns}
    for numeric in numeric_columns:
        for categorical in categorical_columns:
            subset = pd.DataFrame(
                {numeric: frame[numeric], categorical: restricted[categorical]}
            )
            values = pd.to_numeric(subset[numeric], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(values) & subset[categorical].notna().to_numpy()
            pair = subset.loc[mask]
            if len(pair) < 5:
                continue
            groups = [
                group[numeric].to_numpy(dtype=float, na_value=np.nan)
                for _, group in pair.groupby(categorical, observed=True)
            ]
            outcome = stats.eta_squared(groups)
            if outcome is None:
                continue
            eta2, p_value = outcome
            results.append(
                MixedAssociation(
                    numeric=numeric,
                    categorical=categorical,
                    eta_squared=eta2,
                    p_value=p_value,
                    groups=len(groups),
                )
            )
    results.sort(key=lambda item: item.eta_squared, reverse=True)
    return results[:max_pairs]


def _restrict_categories(series: pd.Series) -> pd.Series:
    text = series.astype(str)
    present = series.notna()
    if not bool(present.any()):
        return series
    counts = series.dropna().astype(str).value_counts()
    keep = set(counts.head(CATEGORY_BUCKETS).index)
    restricted = pd.Series(
        np.where(present & text.isin(keep), text, "other"),
        index=series.index,
        dtype=object,
    )
    restricted[~present] = np.nan
    return restricted


def _identifier_name(name: str) -> bool:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    tokens = {token for token in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if token}
    return bool(tokens & {"id", "uuid", "guid", "key", "index", "ref", "code", "row"})


def _preview(frame: pd.DataFrame, rows: int = 8) -> list[dict[str, str]]:
    head = frame.head(rows)
    preview: list[dict[str, str]] = []
    for _, row in head.iterrows():
        preview.append(
            {
                column: truncate("" if is_missing(row[column]) else str(row[column]), 48)
                for column in frame.columns
            }
        )
    return preview


# -------------------------------------------------------------------- quality
def _quality_report(dataset: DatasetInfo, columns: list[ColumnProfile]) -> QualityReport:
    deductions: list[QualityDeduction] = []

    missing_points = min(30.0, dataset.missing_ratio * 40.0)
    if missing_points >= 0.05:
        deductions.append(
            QualityDeduction(
                "Missing cells",
                round(missing_points, 1),
                f"{dataset.missing_cells:,} of {dataset.rows * dataset.columns:,} cells "
                f"({dataset.missing_ratio * 100:.1f}%) are empty.",
            )
        )

    duplicate_points = min(15.0, dataset.duplicate_ratio * 30.0)
    if duplicate_points >= 0.05:
        deductions.append(
            QualityDeduction(
                "Duplicate rows",
                round(duplicate_points, 1),
                f"{dataset.duplicate_rows:,} rows ({dataset.duplicate_ratio * 100:.1f}%) "
                "repeat an earlier row exactly.",
            )
        )

    total = max(1, len(columns))
    constant = sum(1 for column in columns if "constant" in column.flags)
    constant_points = min(10.0, constant / total * 20.0)
    if constant_points >= 0.05:
        deductions.append(
            QualityDeduction(
                "Constant columns",
                round(constant_points, 1),
                f"{constant} column(s) hold a single value and carry no information.",
            )
        )

    empty = sum(1 for column in columns if "empty" in column.flags)
    empty_points = min(15.0, empty / total * 30.0)
    if empty_points >= 0.05:
        deductions.append(
            QualityDeduction(
                "Empty columns",
                round(empty_points, 1),
                f"{empty} column(s) contain no values at all.",
            )
        )

    identifiers = sum(1 for column in columns if "identifier" in column.flags)
    identifier_points = min(10.0, identifiers * 2.0)
    if identifier_points >= 0.05:
        deductions.append(
            QualityDeduction(
                "Identifier-like columns",
                round(identifier_points, 1),
                f"{identifiers} column(s) look like row identifiers; they are excluded "
                "from association tests.",
            )
        )

    high_cardinality = sum(1 for column in columns if "high_cardinality" in column.flags)
    cardinality_points = min(5.0, high_cardinality / total * 10.0)
    if cardinality_points >= 0.05:
        deductions.append(
            QualityDeduction(
                "High-cardinality categories",
                round(cardinality_points, 1),
                f"{high_cardinality} categorical column(s) are mostly unique values.",
            )
        )

    total_points = sum(item.points for item in deductions)
    raw_score = max(0, min(100, round(100.0 - total_points)))
    # A perfect 100 means nothing was deducted; keep the two statements aligned.
    score = 100 if not deductions else min(99, raw_score)
    return QualityReport(score=score, deductions=deductions)


def describe_profile(profile: Profile) -> str:
    """One-paragraph plain-text summary, used by the CLI."""
    top = profile.numeric_associations[0] if profile.numeric_associations else None
    parts = [
        f"{profile.name}: {profile.rows:,} rows x {profile.column_count} columns, "
        f"quality {profile.quality.score}/100."
    ]
    if profile.dataset.missing_ratio:
        parts.append(f"{profile.dataset.missing_ratio * 100:.1f}% cells missing.")
    if top is not None and abs(top.pearson_r or 0.0) >= 0.3:
        parts.append(
            f"Strongest numeric link: {top.left} vs {top.right} "
            f"(r={format_number(top.pearson_r)})."
        )
    return " ".join(parts)
