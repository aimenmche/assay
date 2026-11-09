"""Formatting and JSON-safety helpers shared by the profiler and the report."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def format_int(value: int | float) -> str:
    return f"{int(value):,}"


def epoch_seconds(values: pd.Series) -> np.ndarray:
    """Seconds since the Unix epoch for a datetime series, unit-agnostic.

    pandas 2 and 3 can hold datetimes at different resolutions, so dividing the
    raw ``int64`` view by 1e9 silently breaks. Subtract the epoch instead.
    """
    if values.dt.tz is not None:
        reference = pd.Timestamp("1970-01-01", tz="UTC")
    else:
        reference = pd.Timestamp("1970-01-01")
    return ((values - reference) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def format_number(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "n/a"
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude >= 1_000_000 or magnitude < 0.001:
        return f"{value:.2e}"
    if magnitude >= 1000:
        return f"{value:,.1f}"
    if magnitude >= 100:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.{digits}f}"
    return f"{value:.4f}"


def format_pct(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def format_bytes(value: int | float) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} TB"


def truncate(text: str, limit: int = 64) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def safe_float(value: Any) -> float | None:
    """Convert numpy/pandas scalars to a finite float or None."""
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(converted) or math.isinf(converted):
        return None
    return converted


def to_builtin(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays into JSON-serialisable values."""
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_builtin(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return safe_float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return safe_float(value)
    return value
