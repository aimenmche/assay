"""Dataset loading helpers.

The loader is deliberately small: it reads CSV, TSV and Parquet into a pandas
DataFrame and nothing else. Type coercion is limited to optional date-column
parsing (on by default) that mirrors what users expect from ``parse_dates``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .types import ColumnKind, infer_kind
from .utils import parse_datetimes

SUPPORTED_SUFFIXES = {
    ".csv": "csv",
    ".txt": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".parquet": "parquet",
    ".pq": "parquet",
}


def detect_format(path: str | Path) -> str:
    """Return ``csv``, ``tsv`` or ``parquet`` for a path suffix."""
    suffix = Path(path).suffix.lower()
    if suffix in SUPPORTED_SUFFIXES:
        return SUPPORTED_SUFFIXES[suffix]
    raise ValueError(
        f"unsupported file type {suffix or '(none)'}; "
        f"expected one of {', '.join(sorted(SUPPORTED_SUFFIXES))}"
    )


def load_frame(
    path: str | Path,
    *,
    delimiter: str | None = None,
    encoding: str = "utf-8",
    parse_dates: bool = True,
    low_memory: bool = False,
) -> pd.DataFrame:
    """Load a dataset from disk.

    Parameters
    ----------
    path:
        CSV, TSV or Parquet file.
    delimiter:
        Overrides the delimiter for delimited text files.
    encoding:
        Text encoding for delimited files. Falls back to latin-1 when the
        requested encoding fails.
    parse_dates:
        Parse columns that consistently look like dates into datetimes while
        loading delimited files (default True). Pass False to keep raw strings.
    low_memory:
        Passed through to :func:`pandas.read_csv`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    if not path.is_file():
        raise ValueError(f"not a file: {path}")

    file_format = detect_format(path)

    if file_format == "parquet":
        try:
            return pd.read_parquet(path)
        except ImportError as error:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "reading parquet requires pyarrow or fastparquet: "
                "pip install pyarrow"
            ) from error

    separator = delimiter
    if separator is None:
        separator = "\t" if file_format == "tsv" else ","

    try:
        frame = _read_text(path, separator, encoding, low_memory)
    except UnicodeDecodeError:
        frame = _read_text(path, separator, "latin-1", low_memory)
    if parse_dates:
        _parse_date_columns(frame)
    return frame


def _read_text(
    path: Path,
    separator: str,
    encoding: str,
    low_memory: bool,
) -> pd.DataFrame:
    # ``pd.read_csv(parse_dates=True)`` only parses the index, not columns, so
    # columns are read raw here and parsed explicitly by ``_parse_date_columns``.
    return pd.read_csv(
        path,
        sep=separator,
        encoding=encoding,
        parse_dates=False,
        low_memory=low_memory,
        keep_default_na=True,
    )


def _parse_date_columns(frame: pd.DataFrame) -> None:
    for position in range(frame.shape[1]):
        series = frame.iloc[:, position]
        if infer_kind(series) is not ColumnKind.DATETIME:
            continue
        try:
            parsed = parse_datetimes(series)
        except (TypeError, ValueError):
            continue
        non_null = int(series.notna().sum())
        if non_null and len(parsed) / non_null >= 0.95:
            frame[frame.columns[position]] = parsed.reindex(frame.index)
