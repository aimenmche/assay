"""Tests for HTML report rendering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from assay.drift import compare_frames
from assay.profile import profile_frame
from assay.report.html import render_drift, render_profile


@pytest.fixture()
def profile_html() -> str:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "amount": rng.normal(10.0, 2.0, 80),
            "segment": rng.choice(["alpha", "beta"], 80),
            "flag": rng.choice([True, False], 80),
        }
    )
    return render_profile(profile_frame(frame, name="demo"))


@pytest.fixture()
def drift_html() -> str:
    rng = np.random.default_rng(4)
    reference = pd.DataFrame({"amount": rng.normal(0.0, 1.0, 200)})
    current = pd.DataFrame({"amount": rng.normal(6.0, 1.0, 200)})
    return render_drift(compare_frames(reference, current))


def test_profile_html_is_self_contained(profile_html: str) -> None:
    assert profile_html.startswith("<!doctype html>")
    assert '<html lang="en">' in profile_html
    assert "<svg" in profile_html
    assert "<title>demo — data profile</title>" in profile_html
    assert "<script" not in profile_html.lower()
    assert "<link" not in profile_html.lower()
    assert "@import" not in profile_html
    assert 'src="http' not in profile_html
    assert 'href="http' not in profile_html


def test_profile_html_includes_sections(profile_html: str) -> None:
    for heading in ("Quality", "Schema", "Columns", "Associations", "Preview"):
        assert f">{heading}</h2>" in profile_html
    assert "out of 100" in profile_html


def test_drift_html_is_self_contained(drift_html: str) -> None:
    assert drift_html.startswith("<!doctype html>")
    assert "<svg" in drift_html
    assert "Drift report" in drift_html
    assert "<script" not in drift_html.lower()
    assert "@import" not in drift_html
    assert 'src="http' not in drift_html
    assert 'href="http' not in drift_html


def test_drift_html_shows_verdict(drift_html: str) -> None:
    assert "major" in drift_html
    assert "Distribution comparisons" in drift_html


def test_html_escapes_column_names() -> None:
    frame = pd.DataFrame({"<script>alert(1)</script>": ["a", "b", "c"]})
    html = render_profile(profile_frame(frame, name="<b>bold</b>"))
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "<b>bold</b>" not in html
    assert "&lt;b&gt;bold&lt;/b&gt;" in html


def test_report_has_no_nan_text(profile_html: str) -> None:
    assert ">nan<" not in profile_html
    assert ">None<" not in profile_html


def test_empty_associations_message() -> None:
    html = render_profile(profile_frame(pd.DataFrame({"a": [1, 2, 3, 4]})))
    assert "No associations could be tested" in html


def test_drift_with_no_drifted_columns_has_no_chart_section() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    html = render_drift(compare_frames(frame, frame))
    assert "Distribution comparisons" not in html
