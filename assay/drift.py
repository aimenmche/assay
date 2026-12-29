"""Drift detection between a reference dataset and a current dataset.

The report answers three questions:

1. Did the schema change? Added, removed or retyped columns are listed first.
2. Which columns moved? Numeric columns use the two-sample Kolmogorov-Smirnov
   test and the Population Stability Index; categorical columns use a chi-square
   test, Cramér's V and total variation distance.
3. How much of the dataset moved? The overall verdict is a documented heuristic,
   not a p-value: schema breaks and a large share of drifted columns escalate it.

Thresholds follow the common PSI convention (< 0.10 stable, 0.10-0.25 watch,
> 0.25 drift). They are policy choices, stated in the report, not statistical
laws.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import stats
from .types import ColumnKind, boolean_labels, infer_kind
from .utils import epoch_seconds, format_number, parse_datetimes, to_builtin, unique_string_names
from .version import __version__

PSI_WATCH = 0.10
PSI_DRIFT = 0.25
CATEGORY_LIMIT = 30
NUMERIC_BINS = 10


@dataclass
class Distribution:
    kind: str
    labels: list[str]
    reference: list[float]
    current: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ColumnDrift:
    name: str
    kind: str
    status: str
    detail: str
    metrics: dict[str, Any]
    reference_missing_ratio: float
    current_missing_ratio: float
    distribution: Distribution | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["distribution"] = (
            self.distribution.to_dict() if self.distribution is not None else None
        )
        return to_builtin(payload)


@dataclass
class SchemaDiff:
    added: list[str]
    removed: list[str]
    type_changed: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DriftReport:
    name: str
    reference_name: str
    current_name: str
    reference_rows: int
    current_rows: int
    generated_at: str
    version: str
    options: dict[str, Any]
    schema: SchemaDiff
    columns: list[ColumnDrift]
    overall: str
    drifted_columns: int
    watched_columns: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_builtin(
            {
                "name": self.name,
                "reference_name": self.reference_name,
                "current_name": self.current_name,
                "reference_rows": self.reference_rows,
                "current_rows": self.current_rows,
                "generated_at": self.generated_at,
                "version": self.version,
                "options": self.options,
                "overall": self.overall,
                "drifted_columns": self.drifted_columns,
                "watched_columns": self.watched_columns,
                "schema": self.schema.to_dict(),
                "columns": [column.to_dict() for column in self.columns],
                "notes": self.notes,
            }
        )

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def to_html(self, path: str | Path) -> Path:
        from .report.html import render_drift

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_drift(self), encoding="utf-8")
        return path


def compare_frames(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    name: str | None = None,
    reference_name: str | None = None,
    current_name: str | None = None,
    seed: int = 0,
) -> DriftReport:
    """Compare two DataFrames and return a :class:`DriftReport`."""
    if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise TypeError("compare_frames expects two pandas DataFrames")
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("both datasets need at least one row")
    if reference.shape[1] == 0 or current.shape[1] == 0:
        raise ValueError("both datasets need at least one column")

    reference_columns = unique_string_names(reference.columns)
    current_columns = unique_string_names(current.columns)
    reference = reference.set_axis(reference_columns, axis=1)
    current = current.set_axis(current_columns, axis=1)

    added = [column for column in current_columns if column not in reference_columns]
    removed = [column for column in reference_columns if column not in current_columns]
    common = [column for column in reference_columns if column in current_columns]

    reference_kinds = {column: infer_kind(reference[column]) for column in reference_columns}
    current_kinds = {column: infer_kind(current[column]) for column in current_columns}

    type_changed = [
        {
            "column": column,
            "reference_kind": reference_kinds[column].value,
            "current_kind": current_kinds[column].value,
        }
        for column in common
        if reference_kinds[column] != current_kinds[column]
    ]

    columns: list[ColumnDrift] = []
    for column in common:
        reference_kind = reference_kinds[column]
        current_kind = current_kinds[column]
        if reference_kind != current_kind:
            columns.append(
                ColumnDrift(
                    name=column,
                    kind=reference_kind.value,
                    status="type_changed",
                    detail=(
                        f"Column changed from {reference_kind.value} to "
                        f"{current_kind.value}; distributions are not comparable."
                    ),
                    metrics={
                        "reference_kind": reference_kind.value,
                        "current_kind": current_kind.value,
                    },
                    reference_missing_ratio=float(reference[column].isna().mean()),
                    current_missing_ratio=float(current[column].isna().mean()),
                    distribution=None,
                )
            )
            continue
        columns.append(_compare_column(column, reference_kind, reference[column], current[column]))

    drifted = sum(1 for column in columns if column.status == "drifted")
    watched = sum(1 for column in columns if column.status == "watch")
    overall = _overall_verdict(len(columns), drifted, watched, added, removed, type_changed)

    notes = [
        "Numeric bins are quantiles of the reference data, extended to cover the "
        "current range; a constant reference column falls back to equal-width bins.",
        "Two-sample Kolmogorov-Smirnov p-values use the asymptotic Kolmogorov "
        "distribution; small samples are approximate.",
        f"Categorical comparisons keep the {CATEGORY_LIMIT} most frequent categories "
        "across both datasets and bucket the rest as 'other'.",
        "PSI thresholds: < 0.10 stable, 0.10-0.25 watch, > 0.25 drift. These are "
        "policy conventions, not statistical laws.",
    ]

    return DriftReport(
        name=name or "drift",
        reference_name=reference_name or "reference",
        current_name=current_name or "current",
        reference_rows=len(reference),
        current_rows=len(current),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        version=__version__,
        options={"seed": seed, "psi_watch": PSI_WATCH, "psi_drift": PSI_DRIFT},
        schema=SchemaDiff(added=added, removed=removed, type_changed=type_changed),
        columns=columns,
        overall=overall,
        drifted_columns=drifted,
        watched_columns=watched,
        notes=notes,
    )


# ------------------------------------------------------------------- per column
def _compare_column(
    name: str, kind: ColumnKind, reference: pd.Series, current: pd.Series
) -> ColumnDrift:
    reference_missing = float(reference.isna().mean())
    current_missing = float(current.isna().mean())
    missing_delta = current_missing - reference_missing

    if kind == ColumnKind.NUMERIC:
        result = _compare_numeric(reference, current)
    elif kind == ColumnKind.DATETIME:
        result = _compare_datetime(reference, current)
    elif kind == ColumnKind.BOOLEAN:
        result = _compare_categorical(boolean_labels(reference), boolean_labels(current))
    elif kind == ColumnKind.CATEGORICAL:
        result = _compare_categorical(reference, current)
    elif kind == ColumnKind.TEXT:
        result = _compare_text(reference, current)
    else:  # empty columns in both datasets
        result = {
            "status": "stable",
            "detail": "Both versions of this column are empty.",
            "metrics": {},
            "distribution": None,
        }

    status = _escalate(result["status"], abs(missing_delta))
    metrics = dict(result["metrics"])
    metrics["missing_delta"] = float(missing_delta)
    detail = result["detail"]
    if abs(missing_delta) >= 0.01:
        direction = "rose" if missing_delta > 0 else "fell"
        detail += (
            f" Missing rate {direction} from {reference_missing * 100:.1f}% "
            f"to {current_missing * 100:.1f}%."
        )

    return ColumnDrift(
        name=name,
        kind=kind.value,
        status=status,
        detail=detail,
        metrics=to_builtin(metrics),
        reference_missing_ratio=reference_missing,
        current_missing_ratio=current_missing,
        distribution=result["distribution"],
    )


def _compare_numeric(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    reference_values = _finite(reference)
    current_values = _finite(current)
    if len(reference_values) < 2 or len(current_values) < 2:
        return {
            "status": "watch",
            "detail": "Too few finite values to compare distributions.",
            "metrics": {"reference_count": len(reference_values), "current_count": len(current_values)},
            "distribution": None,
        }

    ks_statistic, ks_p = stats.ks_2samp(reference_values, current_values)
    edges, reference_props, current_props = _numeric_bins(reference_values, current_values)
    psi = stats.population_stability_index(reference_props, current_props)
    mean_reference = float(reference_values.mean())
    mean_current = float(current_values.mean())
    shift = (
        (mean_current - mean_reference) / abs(mean_reference)
        if mean_reference != 0
        else None
    )
    std_reference = float(reference_values.std(ddof=1)) if len(reference_values) > 1 else 0.0
    std_current = float(current_values.std(ddof=1)) if len(current_values) > 1 else 0.0
    std_ratio = std_current / std_reference if std_reference > 0 else None

    status = _numeric_status(psi, ks_statistic, ks_p)
    detail = (
        f"PSI {format_number(psi, 3)}; KS {format_number(ks_statistic, 3)} "
        f"(p={format_number(ks_p, 3)}); mean {format_number(mean_reference)} -> "
        f"{format_number(mean_current)}"
    )
    if shift is not None:
        detail += f" ({shift * 100:+.1f}%)"
    detail += "."

    distribution = Distribution(
        kind="numeric",
        labels=[format_number(float(edge), 3) for edge in edges],
        reference=[float(value) for value in reference_props],
        current=[float(value) for value in current_props],
    )
    return {
        "status": status,
        "detail": detail,
        "metrics": {
            "psi": float(psi),
            "ks_statistic": float(ks_statistic),
            "ks_p_value": float(ks_p),
            "mean_reference": mean_reference,
            "mean_current": mean_current,
            "mean_shift_ratio": shift,
            "std_ratio": std_ratio,
        },
        "distribution": distribution,
        "edges": edges,
    }


def _compare_datetime(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    reference_dates = parse_datetimes(reference)
    current_dates = parse_datetimes(current)
    if len(reference_dates) < 2 or len(current_dates) < 2:
        return {
            "status": "watch",
            "detail": "Too few valid timestamps to compare.",
            "metrics": {},
            "distribution": None,
        }
    reference_epoch = epoch_seconds(reference_dates)
    current_epoch = epoch_seconds(current_dates)
    numeric = _compare_numeric(pd.Series(reference_epoch), pd.Series(current_epoch))
    numeric["detail"] = (
        f"Range {reference_dates.min().date()} to {reference_dates.max().date()} -> "
        f"{current_dates.min().date()} to {current_dates.max().date()}. "
        + numeric["detail"]
    )
    distribution = numeric["distribution"]
    if distribution is not None:
        distribution.kind = "datetime"
        distribution.labels = [
            pd.to_datetime(float(edge), unit="s", utc=True).strftime("%Y-%m-%d")
            for edge in numeric["edges"]
        ]
    return numeric


def _compare_categorical(
    reference: pd.Series, current: pd.Series
) -> dict[str, Any]:
    reference_counts = reference.dropna().astype(str).value_counts()
    current_counts = current.dropna().astype(str).value_counts()
    if len(reference_counts) == 0 or len(current_counts) == 0:
        return {
            "status": "stable",
            "detail": "One side has no values to compare.",
            "metrics": {},
            "distribution": None,
        }

    labels, reference_aligned, current_aligned = _align_categories(
        reference_counts, current_counts
    )
    total_reference = float(reference_aligned.sum())
    total_current = float(current_aligned.sum())
    reference_props = reference_aligned / total_reference
    current_props = current_aligned / total_current
    psi = stats.population_stability_index(reference_props, current_props)
    tvd = stats.total_variation_distance(reference_props, current_props)

    table = np.vstack([reference_aligned, current_aligned])
    cramer, p_value, dof = stats.cramers_v(table[:, table.sum(axis=0) > 0])

    status = _categorical_status(psi, tvd)
    detail = (
        f"PSI {format_number(psi, 3)}; total variation {format_number(tvd, 3)}; "
        f"Cramér's V {format_number(cramer, 3)} (p={format_number(p_value, 3)})."
    )
    distribution = Distribution(
        kind="categorical",
        labels=labels,
        reference=[float(value) for value in reference_props],
        current=[float(value) for value in current_props],
    )
    return {
        "status": status,
        "detail": detail,
        "metrics": {
            "psi": float(psi),
            "total_variation": float(tvd),
            "cramers_v": float(cramer),
            "chi2_p_value": float(p_value),
            "dof": int(dof),
            "categories": len(labels),
        },
        "distribution": distribution,
    }


def _compare_text(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    reference_text = reference.dropna().astype(str)
    current_text = current.dropna().astype(str)
    if len(reference_text) < 2 or len(current_text) < 2:
        return {
            "status": "watch",
            "detail": "Too few non-empty values to compare.",
            "metrics": {},
            "distribution": None,
        }
    reference_lengths = reference_text.str.len().to_numpy(dtype=float)
    current_lengths = current_text.str.len().to_numpy(dtype=float)
    ks_statistic, ks_p = stats.ks_2samp(reference_lengths, current_lengths)
    status = "drifted" if (ks_p < 0.01 and ks_statistic >= 0.1) else (
        "watch" if ks_p < 0.05 else "stable"
    )
    detail = (
        f"Text length KS {format_number(ks_statistic, 3)} "
        f"(p={format_number(ks_p, 3)}); mean length "
        f"{format_number(reference_lengths.mean(), 1)} -> "
        f"{format_number(current_lengths.mean(), 1)}."
    )
    return {
        "status": status,
        "detail": detail,
        "metrics": {
            "ks_statistic": float(ks_statistic),
            "ks_p_value": float(ks_p),
            "mean_length_reference": float(reference_lengths.mean()),
            "mean_length_current": float(current_lengths.mean()),
        },
        "distribution": None,
    }


# --------------------------------------------------------------------- helpers
def _finite(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _numeric_bins(
    reference: np.ndarray, current: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    combined = np.concatenate([reference, current])
    lower, upper = float(combined.min()), float(combined.max())
    if lower == upper:
        upper = lower + 1.0
    quantiles = np.quantile(reference, np.linspace(0.0, 1.0, NUMERIC_BINS + 1))
    inner = np.unique(quantiles[(quantiles > lower) & (quantiles < upper)])
    edges = np.concatenate([[lower], inner, [upper]])
    if len(edges) < 3:
        # The reference has no variation (or only one interior quantile), so
        # quantile bins collapse. Fall back to equal-width bins over the
        # combined range; otherwise PSI would compare a single bin with itself
        # and report zero drift.
        edges = np.linspace(lower, upper, NUMERIC_BINS + 1)
    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)
    reference_total = reference_counts.sum()
    current_total = current_counts.sum()
    reference_props = reference_counts / reference_total if reference_total else np.zeros_like(
        reference_counts, dtype=float
    )
    current_props = current_counts / current_total if current_total else np.zeros_like(
        current_counts, dtype=float
    )
    return edges, reference_props.astype(float), current_props.astype(float)


def _align_categories(
    reference_counts: pd.Series, current_counts: pd.Series
) -> tuple[list[str], np.ndarray, np.ndarray]:
    combined = reference_counts.add(current_counts, fill_value=0).sort_values(ascending=False)
    keep = list(combined.head(CATEGORY_LIMIT).index)
    reference_aligned = np.array(
        [int(reference_counts.get(label, 0)) for label in keep]
        + [int(reference_counts.sum()) - int(sum(reference_counts.get(label, 0) for label in keep))],
        dtype=float,
    )
    current_aligned = np.array(
        [int(current_counts.get(label, 0)) for label in keep]
        + [int(current_counts.sum()) - int(sum(current_counts.get(label, 0) for label in keep))],
        dtype=float,
    )
    labels = [*keep, "other"] if reference_aligned[-1] + current_aligned[-1] > 0 else keep
    if len(labels) == len(keep):
        reference_aligned = reference_aligned[:-1]
        current_aligned = current_aligned[:-1]
    return labels, reference_aligned, current_aligned


def _numeric_status(psi: float, ks_statistic: float, ks_p: float) -> str:
    if psi >= PSI_DRIFT or (ks_p < 0.01 and ks_statistic >= 0.10):
        return "drifted"
    if psi >= PSI_WATCH or ks_p < 0.05:
        return "watch"
    return "stable"


def _categorical_status(psi: float, tvd: float) -> str:
    if psi >= PSI_DRIFT or tvd >= 0.20:
        return "drifted"
    if psi >= PSI_WATCH or tvd >= 0.10:
        return "watch"
    return "stable"


def _escalate(status: str, missing_change: float) -> str:
    if missing_change >= 0.20:
        return "drifted"
    if missing_change >= 0.10 and status == "stable":
        return "watch"
    return status


def _overall_verdict(
    compared: int,
    drifted: int,
    watched: int,
    added: list[str],
    removed: list[str],
    type_changed: list[dict[str, str]],
) -> str:
    if removed or type_changed:
        return "major"
    if compared and drifted / compared >= 0.25:
        return "major"
    if drifted or (compared and watched / compared >= 0.25) or added:
        return "moderate"
    return "stable"


def describe_drift(report: DriftReport) -> str:
    """One-paragraph plain-text summary, used by the CLI."""
    parts = [
        f"{report.reference_name} -> {report.current_name}: {report.overall} drift "
        f"across {len(report.columns)} compared column(s); "
        f"{report.drifted_columns} drifted, {report.watched_columns} to watch."
    ]
    if report.schema.removed:
        parts.append(f"Removed columns: {', '.join(report.schema.removed[:5])}.")
    if report.schema.added:
        parts.append(f"Added columns: {', '.join(report.schema.added[:5])}.")
    return " ".join(parts)
