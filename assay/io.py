"""Dataset loading helpers.

The loader is deliberately small: it reads CSV, TSV and Parquet into a pandas
DataFrame and nothing else. No type coercion happens here beyond what pandas
does by default, because assay profiles the data it is actually given.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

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
        Ask pandas to detect date columns while reading delimited files.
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
        return _read_text(path, separator, encoding, parse_dates, low_memory)
    except UnicodeDecodeError:
        return _read_text(path, separator, "latin-1", parse_dates, low_memory)


def _read_text(
    path: Path,
    separator: str,
    encoding: str,
    parse_dates: bool,
    low_memory: bool,
) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=separator,
        encoding=encoding,
        parse_dates=bool(parse_dates),
        low_memory=low_memory,
        keep_default_na=True,
    )
