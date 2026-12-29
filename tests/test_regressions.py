"""Regression tests for bugs found in the audit of 1.0.0."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from assay.cli import main as cli_main
from assay.drift import compare_frames
from assay.io import load_frame
from assay.profile import BooleanStats, profile_frame
from assay.report.svg import histogram
from assay.stats import chi2_contingency, cramers_v
from assay.types import ColumnKind, infer_kind


class TestColumnNames:
    def test_integer_column_names_are_profiled(self) -> None:
        rng = np.random.default_rng(0)
        data = pd.DataFrame(rng.normal(size=(50, 3)))
        profile = profile_frame(data)
        assert [column.name for column in profile.columns] == ["0", "1", "2"]
        assert profile.numeric_associations
        json.dumps(profile.to_dict(), allow_nan=False)

    def test_integer_column_names_work_in_mixed_associations(self) -> None:
        data = pd.DataFrame(
            {
                0: np.arange(60.0),
                1: np.array(["a", "b", "c"] * 20),
            }
        )
        profile = profile_frame(data)
        assert profile.mixed_associations

    def test_duplicate_and_colliding_names_do_not_crash(self) -> None:
        data = pd.DataFrame(
            np.arange(120.0).reshape(30, 4),
            columns=["a", "a", 1, "1"],
        )
        profile = profile_frame(data)
        names = [column.name for column in profile.columns]
        assert len(names) == len(set(names)) == 4
        assert len(profile.preview[0]) == 4
        report = compare_frames(data, data.copy())
        assert report.overall == "stable"
        assert len({column.name for column in report.columns}) == 4

    def test_schema_command_handles_non_string_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "p.parquet"
        pd.DataFrame(np.arange(40.0).reshape(20, 2)).to_parquet(path, index=False)
        target = tmp_path / "schema.json"
        assert cli_main(["schema", str(path), "--json", str(target)]) == 0
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert [c["name"] for c in payload["columns"]] == ["0", "1"]


class TestTopKPreview:
    def test_top_k_controls_preview_rows(self) -> None:
        data = pd.DataFrame({"a": range(30), "b": range(30)})
        assert len(profile_frame(data).preview) == 8
        assert len(profile_frame(data, top_k=3).preview) == 3
        assert len(profile_frame(data, top_k=0).preview) == 0

    def test_negative_top_k_rejected(self) -> None:
        with pytest.raises(ValueError):
            profile_frame(pd.DataFrame({"a": [1, 2, 3]}), top_k=-1)

    def test_cli_top_k_flag_is_honoured(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "data.csv"
        pd.DataFrame({"a": range(20), "b": range(20)}).to_csv(csv_path, index=False)
        assert (
            cli_main(
                ["profile", str(csv_path), "--top-k", "4", "--out-dir", str(tmp_path), "--quiet"]
            )
            == 0
        )
        payload = json.loads((tmp_path / "data-profile.json").read_text(encoding="utf-8"))
        assert len(payload["preview"]) == 4
        assert payload["options"]["top_k"] == 4

        # Default preview remains the documented eight rows.
        assert (
            cli_main(["profile", str(csv_path), "--out-dir", str(tmp_path), "--quiet"]) == 0
        )
        payload = json.loads((tmp_path / "data-profile.json").read_text(encoding="utf-8"))
        assert len(payload["preview"]) == 8


class TestBooleanDrift:
    @pytest.mark.parametrize(
        ("left", "right"),
        [
            (["TRUE", "FALSE"], ["true", "false"]),
            (["YES", "NO"], ["Yes", "No"]),
            ([" y ", " n "], ["Y", "N"]),
            (["t", "f"], ["T", "F"]),
        ],
    )
    def test_equivalent_boolean_encodings_are_stable(
        self, left: list[str], right: list[str]
    ) -> None:
        reference = pd.DataFrame({"flag": left * 40})
        current = pd.DataFrame({"flag": right * 40})
        assert infer_kind(reference["flag"]) is ColumnKind.BOOLEAN
        report = compare_frames(reference, current)
        column = report.columns[0]
        assert column.kind == ColumnKind.BOOLEAN.value
        assert column.status == "stable"
        assert column.metrics["psi"] == pytest.approx(0.0, abs=1e-6)

    def test_synonym_booleans_match_profile_counts(self) -> None:
        reference = pd.DataFrame({"flag": ["yes", "no"] * 50})
        current = pd.DataFrame({"flag": ["true", "false"] * 50})
        profile = profile_frame(current)
        boolean_stats = profile.columns[0].stats
        assert isinstance(boolean_stats, BooleanStats)
        assert boolean_stats.true_ratio == pytest.approx(0.5)
        report = compare_frames(reference, current)
        assert report.columns[0].status == "stable"


class TestDatetimeParsing:
    def test_mixed_date_formats_not_dropped(self) -> None:
        values = pd.Series(
            ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05 10:30:00"] * 4
        )
        assert infer_kind(values) is ColumnKind.DATETIME
        profile = profile_frame(pd.DataFrame({"when": values}))
        column = profile.columns[0]
        assert column.stats is not None
        assert column.stats.maximum is not None
        assert column.stats.maximum.startswith("2024-01-05T10:30")
        assert sum(column.stats.histogram_counts) == 20

        # Identical instants written in uniform ISO format must not read as drift.
        current = pd.DataFrame({"when": [pd.Timestamp(item).isoformat() for item in values]})
        report = compare_frames(pd.DataFrame({"when": values}), current)
        assert report.columns[0].kind == "datetime"
        assert report.columns[0].status == "stable"

    def test_mixed_timezones_do_not_crash(self) -> None:
        values = pd.Series(
            [
                "2024-01-01T00:00:00+02:00",
                "2024-01-02T00:00:00Z",
                "2024-01-03T12:00:00-05:00",
                "2024-01-04T00:00:00+00:00",
            ]
            * 4
        )
        assert infer_kind(values) is ColumnKind.DATETIME
        profile = profile_frame(pd.DataFrame({"when": values}))
        assert profile.columns[0].stats is not None
        report = compare_frames(
            pd.DataFrame({"when": values}),
            pd.DataFrame({"when": values}),
        )
        assert report.columns[0].status == "stable"

    def test_load_frame_parses_date_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "events.csv"
        pd.DataFrame(
            {"id": [1, 2, 3], "when": ["2024-01-01", "2024-01-02", "2024-01-03"], "val": [1.5, 2.0, 3.5]}
        ).to_csv(path, index=False)
        frame = load_frame(path)
        assert pd.api.types.is_datetime64_any_dtype(frame["when"])
        assert pd.api.types.is_integer_dtype(frame["id"])
        assert pd.api.types.is_float_dtype(frame["val"])
        assert pd.api.types.is_integer_dtype(frame["id"])

        raw = load_frame(path, parse_dates=False)
        assert not pd.api.types.is_datetime64_any_dtype(raw["when"])


class TestNonFiniteAssociations:
    def test_infinite_values_excluded_from_pairwise_n(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=100)
        y = x * 2.0 + rng.normal(size=100) * 0.1
        x_inf = x.copy()
        x_inf[:10] = np.inf
        y_inf = y.copy()
        y_inf[10:15] = -np.inf
        profile = profile_frame(pd.DataFrame({"x": x_inf, "y": y_inf}))
        pair = next(a for a in profile.numeric_associations if {a.left, a.right} == {"x", "y"})
        assert pair.n == 85
        assert pair.pearson_r is not None and pair.pearson_r > 0.9

    def test_mixed_association_group_count_matches_finite_groups(self) -> None:
        n = 60
        group = np.array(["a", "b", "c"] * 20)
        values = np.arange(n, dtype=float)
        values[group == "a"] = np.inf  # group "a" entirely infinite
        profile = profile_frame(pd.DataFrame({"v": values, "g": group}))
        assert len(profile.mixed_associations) == 1
        assert profile.mixed_associations[0].groups == 2


class TestStatsAndCharts:
    def test_chi2_dof_ignores_zero_rows_and_columns(self) -> None:
        _, _, dof = chi2_contingency(np.array([[10, 20], [0, 0], [5, 5], [0, 0]]))
        assert dof == 1
        with_zero = cramers_v(np.array([[10, 20, 0], [0, 0, 0], [5, 5, 0]]))
        clean = cramers_v(np.array([[10, 20], [5, 5]]))
        assert with_zero[0] == pytest.approx(clean[0])
        assert with_zero[2] == clean[2] == 1

    def test_numeric_histogram_labels_show_ranges_and_last_edge(self) -> None:
        out = histogram(["0", "10", "20", "30"], [5, 10, 15])
        assert "0 to 10: 5" in out
        assert "20 to 30: 15" in out
        assert ">30</text>" in out

    def test_categorical_histogram_keeps_category_labels(self) -> None:
        out = histogram(["cat_a", "cat_b"], [0.5, 0.5], percent=True)
        assert "cat_a: 50%" in out
        assert ">cat_a</text>" in out
        assert ">cat_b</text>" in out

    def test_label_positions_include_last_tick_and_stay_bounded(self) -> None:
        from assay.report.svg import _label_positions

        for count in (1, 5, 6, 7, 8, 13, 14, 15, 40):
            positions = _label_positions(count)
            assert positions == sorted(set(positions))
            assert len(positions) <= 7
            assert positions[0] == 0
            assert positions[-1] == count - 1


class TestUnhashableCells:
    def test_list_cells_do_not_crash_profile(self) -> None:
        data = pd.DataFrame({"tags": [["a", "b"], ["c"], ["a"], None], "num": [1, 2, 3, 4]})
        profile = profile_frame(data)
        json.dumps(profile.to_dict(), allow_nan=False)
        assert profile.columns[0].name == "tags"
