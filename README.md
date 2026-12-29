# assay

**Profile a dataset. Compare two versions of it. Get a report you can read without a browser tab, a server or a chart library.**

`assay` is a small Python CLI and library for data profiling and drift detection. Point it at a CSV, TSV or Parquet file and it writes a single-file HTML report plus a JSON document. Run it on yesterday's data and today's data and it tells you which columns moved, by how much, and whether the change is large enough to care about.

[![CI](https://github.com/aimenmche/assay/actions/workflows/ci.yml/badge.svg)](https://github.com/aimenmche/assay/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2563eb)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-059669)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-3730a3)](pyproject.toml)

![assay profile report on Palmer Penguins data](docs/profile-preview.png)

*The image above is not a mock-up. It is a screenshot of the real report in [`docs/penguins-profile.html`](docs/penguins-profile.html), generated from the real Palmer Penguins dataset by [`examples/penguins_demo.py`](examples/penguins_demo.py).*

**Demo reports:** [profile](https://aimenmche.github.io/assay/penguins-profile.html) · [drift, 2007 → 2009](https://aimenmche.github.io/assay/penguins-drift.html)

---

## Why this exists

Most profiling tools answer "what is in this table?". Fewer answer "what changed since last week, and is that change real?". `assay` does both with one dependency-light package:

- **One HTML file per report.** CSS and SVG charts are inlined. No JavaScript, no CDN, no fonts to fetch. Open it from disk, email it, commit it.
- **Statistics you can audit.** Pearson, Spearman, chi-square, Cramér's V, η², Kolmogorov–Smirnov, PSI and total variation distance are implemented in roughly 370 lines of readable numpy. No scipy.
- **Honest defaults.** Every calculation is documented below, including the caps and the thresholds. The report states its own limitations.
- **Deterministic.** Same input and seed → same output.
- **A JSON contract.** The HTML is for humans; the JSON is for pipelines.

This is not a dashboard, a data catalog or a database client. It is a profiler and a drift checker.

## Install

```bash
git clone https://github.com/aimenmche/assay.git
cd assay
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e .
```

Runtime dependencies are `pandas>=2.0` and `numpy>=1.24`. Parquet support needs `pip install -e ".[parquet]"` (pyarrow). The package is not published on PyPI; install it from source.

## Use

### CLI

```bash
# Profile one dataset. Writes reports/data-profile.html and reports/data-profile.json
assay profile data/penguins.csv

# Compare a reference dataset with a newer one
assay compare last_week.csv this_week.csv

# Print the inferred schema as JSON, without computing statistics
assay schema data/penguins.csv
```

Useful flags:

| Flag | Applies to | Meaning |
|---|---|---|
| `--out-dir DIR` | profile, compare | Where reports go (default `reports/`) |
| `--html PATH`, `--json PATH` | profile, compare | Explicit output paths |
| `--no-html`, `--no-json` | profile, compare | Skip one format |
| `--name NAME` | profile, compare | Report title and file stem |
| `--top-k N` | profile | Rows in the data preview table (default `8`, `0` disables it) |
| `--reference-name`, `--current-name` | compare | Labels for the two sides |
| `--fail-on {never,drift,major}` | compare | Exit code policy (default `major`) |
| `--seed N` | profile, compare | Seed for association sampling |

`assay compare` exits with status **3** when the requested verdict is reached, which makes it usable as a CI gate:

```bash
assay compare reference.parquet current.parquet --quiet || echo "data changed"
```

### Library

```python
import pandas as pd
from assay import compare_frames, profile_frame

frame = pd.read_csv("data/penguins.csv")

profile = profile_frame(frame, name="Palmer Penguins", source="data/penguins.csv")
print(profile.quality.score)          # 99
print(profile.rows, profile.column_count)
profile.to_html("penguins-profile.html")
profile.to_json("penguins-profile.json")

reference = frame[frame["year"] == 2007]
current = frame[frame["year"] == 2009]
report = compare_frames(reference, current, reference_name="2007", current_name="2009")
print(report.overall)                 # "major"
print(report.drifted_columns)         # 2
report.to_html("penguins-drift.html")
```

Both report objects expose their data as dataclasses and as dictionaries (`to_dict()`). The JSON shape is:

```json
{
  "name": "Palmer Penguins",
  "rows": 344,
  "columns": 8,
  "schema": [{"name": "...", "kind": "...", "dtype": "...", "stats": {}}],
  "dataset": {"rows": 344, "missing_cells": 19, "duplicate_rows": 0},
  "quality": {"score": 99, "deductions": []},
  "associations": {"numeric": [], "categorical": [], "mixed": []},
  "correlations": {"names": [], "matrix": []},
  "preview": [],
  "notes": []
}
```

## What the report contains

**Profile**

- Dataset cards: rows, columns, missing cells, duplicate rows, memory.
- A 0–100 quality score with an itemised list of every deduction.
- Schema table: inferred kind, pandas dtype, non-null count, distinct values, missing share, flags.
- One card per column with the statistics that suit its kind:
  - numeric: mean, sample standard deviation, min/P25/median/P75/max, skew, kurtosis, IQR outliers, histogram;
  - categorical: mode and its share, entropy, rare categories, top values;
  - text: length distribution, mean words, most frequent tokens;
  - datetime: range, span, median gap, granularity, duplicate share, histogram;
  - boolean: true/false counts and shares.
- Associations: a Pearson heatmap, numeric pair table, categorical pair table (bias-corrected Cramér's V) and numeric-by-category table (η²).
- The first eight rows, truncated.

**Drift**

- Reference/current row counts and an overall verdict badge.
- Schema diff: added, removed and retyped columns.
- One row per comparable column with PSI, test p-value and a plain-language detail line.
- Side-by-side distribution charts for drifted and watched columns.
- A methods panel restating the thresholds.

## What the demo found

The committed reports are built from the real Palmer Penguins dataset: 344 penguins, 8 columns, 19 missing cells (0.7%), no duplicate rows. Some results worth checking against the report:

- Quality score **99/100**: the only deduction is the 19 missing cells (0.3 points).
- Strongest numeric association: **flipper length vs body mass**, Pearson **r = 0.871**, Spearman **ρ = 0.840**, n = 342, p ≈ 4.4 × 10⁻¹⁰⁷.
- Strongest mixed association: **species explains 77.8%** of the variance in flipper length (η², F-test p ≈ 1.4 × 10⁻¹¹¹).
- 2007 (110 rows) vs 2009 (120 rows), with the cohort column dropped because it is constant by construction: verdict **major**.
  - **Drifted:** flipper length (PSI 0.608), bill length (PSI 0.492).
  - **Watch:** bill depth (PSI 0.193).
  - **Stable:** body mass (PSI 0.099), species, island, sex.
  - The missing share of `sex` fell from 6.4% to 2.5%. Missingness changes are reported alongside distribution changes.

The verdict is `major` because 2 of 7 compared columns drifted, and the policy below escalates at 25%. That is a rule of this tool, not a claim that the penguins changed overnight.

## Methods

All tests are two-sided unless stated. Non-finite numeric values are excluded before every calculation and counted in the report.

### Column kinds

1. All values null → `empty`.
2. Boolean dtype → `boolean`.
3. Datetime dtype → `datetime`.
4. Numeric dtype → `numeric`.
5. String column whose first 200 non-null values match a date pattern in ≥ 90% of cases and parse in ≥ 95% → `datetime`.
6. String column with only boolean vocabulary (`true/false/yes/no/y/n/t/f`) → `boolean`.
7. String column with distinct ratio > 0.5 and median length ≥ 24 characters or ≥ 4 words → `text`.
8. Everything else → `categorical`.

Flags are separate from kinds: `constant`, `empty`, `mostly_missing` (≥ 50% null), `identifier` (all non-null values distinct, for categorical columns or numeric columns with an `id`-like name), and `high_cardinality` (> 50 distinct values and distinct ratio > 0.5).

### Numeric

Mean and standard deviation (`ddof=1`), min, quartiles and median, skewness and excess kurtosis (pandas definitions), zero and negative counts, infinite counts, and IQR outliers (`< P25 − 1.5·IQR` or `> P75 + 1.5·IQR`). Histograms use `ceil(log2 n) + 1` bins, clamped to 5–40.

### Association tests

| Pair | Measure | Test |
|---|---|---|
| numeric × numeric | Pearson r, Spearman ρ (average ranks) | t-test on r with n − 2 dof |
| categorical × categorical | bias-corrected Cramér's V | Pearson chi-square |
| numeric × categorical | η² (correlation ratio) | F-test with k − 1 and n − k dof |

Cramér's V uses the Bergsma bias correction:

```
φ²      = χ² / n
φ²corr  = max(0, φ² − (r−1)(c−1)/(n−1))
V       = sqrt(φ²corr / min(r_corr − 1, c_corr − 1))
r_corr  = r − (r−1)²/(n−1)
```

η² is `SS_between / SS_total`; its F statistic is `(η²/(k−1)) / ((1−η²)/(n−k))`.

### Drift

**Numeric:** two-sample Kolmogorov–Smirnov with the asymptotic Kolmogorov distribution, plus PSI over 10 bins. Bins are deciles of the reference column, extended to cover the current range; a constant reference falls back to equal-width bins. PSI uses ε = 10⁻⁶ smoothing and renormalisation.

**Categorical:** chi-square and Cramér's V on the 30 most frequent categories across both sides, plus PSI and total variation distance (`0.5 · Σ|a − e|`). Boolean columns use the same path.

**Datetime:** converted to epoch seconds and compared as numeric; chart labels are dates.

**Text:** Kolmogorov–Smirnov on string lengths only. Content is not compared.

Status rules:

| Kind | Drifted when | Watch when |
|---|---|---|
| numeric | PSI ≥ 0.25 **or** (KS p < 0.01 **and** D ≥ 0.10) | PSI ≥ 0.10 **or** KS p < 0.05 |
| categorical | PSI ≥ 0.25 **or** TVD ≥ 0.20 | PSI ≥ 0.10 **or** TVD ≥ 0.10 |
| any | missing share moved by ≥ 20 points | missing share moved by ≥ 10 points |

Overall verdict:

- **major** — a column was removed or retyped, or at least 25% of common columns drifted;
- **moderate** — at least one column drifted, at least 25% are on watch, or a column was added;
- **stable** — none of the above.

PSI's 0.10/0.25 cut-offs are industry conventions, not statistical laws. They are policy, and the report says so.

### Quality score

Start at 100 and subtract:

| Issue | Weight | Cap |
|---|---|---|
| Missing cells | 40 × missing ratio | 30 |
| Exact duplicate rows | 30 × duplicate ratio | 15 |
| Constant columns | 20 × share of columns | 10 |
| Empty columns | 30 × share of columns | 15 |
| Identifier-like columns | 2 per column | 10 |
| High-cardinality categories | 10 × share of columns | 5 |

Deductions below 0.05 points are not listed. The score is rounded to an integer and capped at 99 whenever any deduction exists, so a perfect 100 always means "nothing was deducted". It measures hygiene, not analytical usefulness.

### Caps and determinism

- Associations use pairwise-complete rows and a deterministic sample of at most **20,000** rows (`seed`, default 0). The report records when sampling happened.
- At most **25** pairs are kept per association family, sorted by effect size.
- Association tests use at most **30** numeric columns (highest variance) and **25** categorical columns (highest cardinality).
- Categorical tests bucket all but the **20** most frequent categories into `other`.
- The correlation heatmap shows at most **10** numeric columns.
- Preview is 8 rows, values truncated to 48 characters.

Every cap that actually changed the output is written into the report's notes.

## Limitations

These are deliberate, and none of them are hidden by the report:

- **No confidence intervals for PSI or Cramér's V.** PSI is reported as a point estimate.
- **Asymptotic p-values.** KS uses the asymptotic distribution, which is approximate for small samples; the t and F tests assume their usual conditions. There is no exact permutation testing.
- **No multiple-comparison correction.** Dozens of pairs are tested at once; treat individual p-values as exploratory.
- **Kind inference is heuristic.** A numeric ID with an unhelpful name will be profiled as numeric, and a short free-text column can be read as categorical.
- **Drift only compares common columns.** Schema changes are listed separately rather than scored.
- **PSI depends on binning.** Results can move when the reference distribution changes; the exact rule is documented above.
- **Text drift is length-only.** Vocabulary or embedding drift is out of scope.
- **No time-series or segment-level drift.** This compares two tables, not a table over time, and does not test drift inside subgroups.
- **No missingness patterns.** Only rates are compared, not where the gaps are.
- **No database or cloud connectors.** Files only.
- **JSON is not schema-versioned yet.** Treat it as stable within a major version, not as a formal contract.
- **Quality score is a heuristic.** It is useful for triage and comparison between runs, not a certification.
- **Wide or long datasets make large reports.** Every profiled column gets a card and, where possible, a chart.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

The suite has **133 tests** covering closed-form statistical values, kind inference, profiling, drift, HTML escaping, self-containment and the CLI. CI runs the same commands on Python 3.10, 3.11 and 3.12. CI is the source of truth for the badge at the top.

```
assay/
  assay/
    cli.py          command-line entry point
    io.py           CSV/TSV/Parquet loading
    profile.py      profiling, quality score, associations
    drift.py        schema diff, per-column drift, verdict
    stats.py        gamma/beta functions and all tests (numpy only)
    types.py        column-kind inference
    utils.py        formatting, JSON safety, epoch conversion
    report/
      html.py       profile and drift renderers
      svg.py        histogram, bar, heatmap, gauge
      css.py        inline stylesheet
  tests/            133 tests
  examples/         reproducibility script for the demo reports
  data/             real Palmer Penguins CSV + attribution
  docs/             generated reports, screenshots, GitHub Pages entry point
```

## Data

`data/penguins.csv` is the real Palmer Penguins dataset (Gorman, Williams & Fraser, 2014), CC0, committed unmodified. Attribution and the upstream link are in [`data/README.md`](data/README.md).

## License

Code: MIT. Demo data: CC0. See [`LICENSE`](LICENSE) and [`data/README.md`](data/README.md).
