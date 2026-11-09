"""Reproduce the demo reports in ``docs/`` from the real Palmer Penguins data.

Run from the repository root:

    python examples/penguins_demo.py

Source data: https://github.com/allisonhorst/palmerpenguins
Citation: Gorman KB, Williams TD, Fraser WR (2014). Ecological sexual dimorphism
and environmental variability within a community of Antarctic penguins (genus
Pygoscelis). PLoS ONE 9(3): e90081.
"""

from __future__ import annotations

from pathlib import Path

from assay import compare_frames, load_frame, profile_frame

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "penguins.csv"
DOCS = ROOT / "docs"


def main() -> None:
    frame = load_frame(DATA)
    DOCS.mkdir(exist_ok=True)

    profile = profile_frame(
        frame,
        name="Palmer Penguins",
        source="data/penguins.csv",
    )
    profile.to_html(DOCS / "penguins-profile.html")
    profile.to_json(DOCS / "penguins-profile.json")

    reference = frame[frame["year"] == 2007].drop(columns="year").reset_index(drop=True)
    current = frame[frame["year"] == 2009].drop(columns="year").reset_index(drop=True)
    drift = compare_frames(
        reference,
        current,
        name="penguins-2007-vs-2009",
        reference_name="2007",
        current_name="2009",
    )
    drift.to_html(DOCS / "penguins-drift.html")
    drift.to_json(DOCS / "penguins-drift.json")

    print(
        f"profile: {profile.rows} rows, {profile.column_count} columns, "
        f"quality {profile.quality.score}/100"
    )
    print(
        f"drift: {drift.overall}, {drift.drifted_columns} drifted, "
        f"{drift.watched_columns} to watch "
        f"({len(reference)} rows in 2007 vs {len(current)} in 2009)"
    )


if __name__ == "__main__":
    main()
