"""Command-line interface.

Three commands, one job each:

``assay profile data.csv``
    Write a profile report.

``assay compare before.csv after.csv``
    Write a drift report. Exits with status 3 when the overall verdict is
    ``major``, so it can gate a data pipeline.

``assay schema data.csv``
    Print the inferred schema as JSON without computing distribution
    statistics.

Reports default to ``reports/<name>-profile.html`` and
``reports/<name>-profile.json``; pass ``--out-dir`` to change the location.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .drift import compare_frames, describe_drift
from .io import load_frame
from .profile import describe_profile, profile_frame
from .types import ColumnKind, infer_kind
from .utils import safe_nunique, unique_string_names
from .version import __version__

EXIT_MAJOR_DRIFT = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assay",
        description="Profile datasets and detect drift between two versions of one.",
    )
    parser.add_argument("--version", action="version", version=f"assay {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    profile = subparsers.add_parser(
        "profile", help="profile a single dataset"
    )
    profile.add_argument("data", help="CSV, TSV or Parquet file")
    profile.add_argument("--name", help="report title (defaults to the file name)")
    profile.add_argument("--out-dir", default="reports", help="output directory")
    profile.add_argument("--html", help="explicit HTML output path")
    profile.add_argument("--json", dest="json_path", help="explicit JSON output path")
    profile.add_argument("--no-html", action="store_true", help="skip the HTML report")
    profile.add_argument("--no-json", action="store_true", help="skip the JSON output")
    profile.add_argument(
        "--top-k", type=int, default=8, help="preview rows to keep (default: 8)"
    )
    profile.add_argument("--seed", type=int, default=0, help="sampling seed")
    profile.add_argument("--max-association-rows", type=int, default=20_000)
    profile.add_argument("--max-pairs", type=int, default=25)
    profile.add_argument("--quiet", action="store_true", help="suppress the summary line")

    compare = subparsers.add_parser(
        "compare", help="compare a reference dataset with a current one"
    )
    compare.add_argument("reference", help="baseline CSV, TSV or Parquet file")
    compare.add_argument("current", help="new CSV, TSV or Parquet file")
    compare.add_argument("--name", help="report title")
    compare.add_argument("--reference-name", help="label for the baseline")
    compare.add_argument("--current-name", help="label for the new data")
    compare.add_argument("--out-dir", default="reports", help="output directory")
    compare.add_argument("--html", help="explicit HTML output path")
    compare.add_argument("--json", dest="json_path", help="explicit JSON output path")
    compare.add_argument("--no-html", action="store_true", help="skip the HTML report")
    compare.add_argument("--no-json", action="store_true", help="skip the JSON output")
    compare.add_argument("--seed", type=int, default=0, help="sampling seed")
    compare.add_argument(
        "--fail-on",
        choices=("never", "drift", "major"),
        default="major",
        help="exit with status 3 when this verdict is reached (default: major)",
    )
    compare.add_argument("--quiet", action="store_true", help="suppress the summary line")

    schema = subparsers.add_parser("schema", help="print the inferred schema as JSON")
    schema.add_argument("data", help="CSV, TSV or Parquet file")
    schema.add_argument("--json", dest="json_path", help="write to a file instead of stdout")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "profile":
            return _profile(args)
        if args.command == "compare":
            return _compare(args)
        if args.command == "schema":
            return _schema(args)
    except (FileNotFoundError, ValueError, RuntimeError, TypeError) as error:
        print(f"assay: error: {error}", file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command}")
    return 1


# ------------------------------------------------------------------- commands
def _profile(args: argparse.Namespace) -> int:
    frame = load_frame(args.data)
    profile = profile_frame(
        frame,
        name=args.name or Path(args.data).stem,
        source=str(Path(args.data)),
        seed=args.seed,
        top_k=args.top_k,
        max_association_rows=args.max_association_rows,
        max_pairs=args.max_pairs,
    )

    out_dir = Path(args.out_dir)
    stem = _slug(args.name or Path(args.data).stem)
    written: list[Path] = []
    if not args.no_html:
        target = Path(args.html) if args.html else out_dir / f"{stem}-profile.html"
        written.append(profile.to_html(target))
    if not args.no_json:
        target = Path(args.json_path) if args.json_path else out_dir / f"{stem}-profile.json"
        written.append(profile.to_json(target))

    if not args.quiet:
        print(describe_profile(profile))
        for path in written:
            print(f"  wrote {path}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    reference = load_frame(args.reference)
    current = load_frame(args.current)
    report = compare_frames(
        reference,
        current,
        name=args.name or f"{Path(args.reference).stem}-vs-{Path(args.current).stem}",
        reference_name=args.reference_name or Path(args.reference).stem,
        current_name=args.current_name or Path(args.current).stem,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    stem = _slug(report.name)
    written: list[Path] = []
    if not args.no_html:
        target = Path(args.html) if args.html else out_dir / f"{stem}-drift.html"
        written.append(report.to_html(target))
    if not args.no_json:
        target = Path(args.json_path) if args.json_path else out_dir / f"{stem}-drift.json"
        written.append(report.to_json(target))

    if not args.quiet:
        print(describe_drift(report))
        for path in written:
            print(f"  wrote {path}")

    if args.fail_on == "never":
        return 0
    if args.fail_on == "drift" and report.overall in {"moderate", "major"}:
        return EXIT_MAJOR_DRIFT
    if args.fail_on == "major" and report.overall == "major":
        return EXIT_MAJOR_DRIFT
    return 0


def _schema(args: argparse.Namespace) -> int:
    frame = load_frame(args.data)
    frame = frame.set_axis(unique_string_names(frame.columns), axis=1)
    columns = []
    for name in frame.columns:
        series = frame[name]
        kind = infer_kind(series)
        columns.append(
            {
                "name": name,
                "dtype": str(series.dtype),
                "kind": kind.value,
                "non_null": int(series.notna().sum()),
                "unique": safe_nunique(series),
            }
        )
    payload = {
        "file": str(args.data),
        "rows": len(frame),
        "columns": columns,
        "kind_counts": _kind_counts(columns),
        "assay_version": __version__,
    }
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


# -------------------------------------------------------------------- helpers
def _kind_counts(columns: list[dict[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {kind.value: 0 for kind in ColumnKind}
    for column in columns:
        counts[str(column["kind"])] += 1
    return {key: value for key, value in sorted(counts.items()) if value}


def _slug(text: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in {"-", "_"} else "-"
        for character in text.strip().lower()
    )
    collapsed = "-".join(part for part in cleaned.split("-") if part)
    return collapsed or "dataset"
