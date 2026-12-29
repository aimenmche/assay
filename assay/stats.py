"""Statistical tests and effect sizes, implemented with numpy only.

Assay deliberately avoids scipy. The few distribution functions it needs are
small, well understood, and implemented here so every number in a report can be
traced back to the formula that produced it. The implementations follow the
classical numerical recipes (series and continued-fraction expansions) and are
covered by tests against closed-form values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_EPS = 1e-14
_FPMIN = 1e-300
_MAX_ITER = 1000


# --------------------------------------------------------------------- gamma
def _gamma_series(a: float, x: float) -> float:
    """Lower regularized gamma P(a, x) by series expansion."""
    log_gamma = math.lgamma(a)
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(_MAX_ITER):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * _EPS:
            break
    return total * math.exp(-x + a * math.log(x) - log_gamma)


def _gamma_continued_fraction(a: float, x: float) -> float:
    """Upper regularized gamma Q(a, x) by continued fraction."""
    log_gamma = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b if b != 0.0 else 1.0 / _FPMIN
    h = d
    for index in range(1, _MAX_ITER):
        an = -index * (index - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return math.exp(-x + a * math.log(x) - log_gamma) * h


def gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function Q(a, x)."""
    if a <= 0.0:
        raise ValueError("a must be positive")
    if x < 0.0:
        raise ValueError("x must be non-negative")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gamma_series(a, x)
    return _gamma_continued_fraction(a, x)


# ---------------------------------------------------------------------- beta
def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


# --------------------------------------------------------------- distributions
def chi2_sf(statistic: float, dof: int) -> float:
    """Upper tail of the chi-square distribution."""
    if dof <= 0:
        return 1.0
    if statistic <= 0.0:
        return 1.0
    return _clamp01(gammaincc(dof / 2.0, statistic / 2.0))


def t_p_two_sided(t: float, dof: float) -> float:
    """Two-sided p-value for a t statistic."""
    if dof <= 0:
        return 1.0
    if not math.isfinite(t):
        return 0.0
    x = dof / (dof + t * t)
    return _clamp01(betainc(dof / 2.0, 0.5, x))


def f_p_right_tail(f: float, df1: float, df2: float) -> float:
    """Upper tail of the F distribution."""
    if df1 <= 0 or df2 <= 0:
        return 1.0
    if f <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f)
    return _clamp01(betainc(df2 / 2.0, df1 / 2.0, x))


def kolmogorov_q(lam: float) -> float:
    """Q(lambda) = P(D_n > observed) for the Kolmogorov distribution."""
    if lam <= 0.0:
        return 1.0
    if lam < 1e-4:
        return 1.0
    total = 0.0
    for k in range(1, 501):
        term = 2.0 * (-1.0) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-12:
            break
    return _clamp01(total)


# ------------------------------------------------------------------- measures
@dataclass
class Correlation:
    coefficient: float
    p_value: float
    n: int

    def to_dict(self) -> dict:
        return {"coefficient": round(self.coefficient, 6), "p_value": round(self.p_value, 6), "n": self.n}


def _finite_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("arrays must have the same length")
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def pearson(x: np.ndarray, y: np.ndarray) -> Correlation | None:
    """Pearson product-moment correlation with a two-sided t-test p-value."""
    x, y = _finite_pair(x, y)
    n = len(x)
    if n < 3:
        return None
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = math.sqrt(float(x_centered @ x_centered) * float(y_centered @ y_centered))
    if denominator == 0.0:
        return None
    r = float(np.clip(float(x_centered @ y_centered) / denominator, -1.0, 1.0))
    if abs(r) >= 1.0:
        return Correlation(r, 0.0, n)
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    return Correlation(r, t_p_two_sided(t, n - 2), n)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with average handling of ties (the definition Spearman needs)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(sorted_values):
        end = start
        while end + 1 < len(sorted_values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        if end > start:
            ranks[order[start : end + 1]] = (start + end + 2) / 2.0
        start = end + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> Correlation | None:
    """Spearman rank correlation (t approximation for the p-value)."""
    x, y = _finite_pair(x, y)
    if len(x) < 3:
        return None
    return pearson(_average_ranks(x), _average_ranks(y))


def ks_2samp(sample_a: np.ndarray, sample_b: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    a = np.sort(np.asarray(sample_a, dtype=float).ravel())
    b = np.sort(np.asarray(sample_b, dtype=float).ravel())
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("nan"), float("nan")
    pooled = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, pooled, side="right") / n
    cdf_b = np.searchsorted(b, pooled, side="right") / m
    statistic = float(np.max(np.abs(cdf_a - cdf_b)))
    effective = math.sqrt(n * m / (n + m))
    lam = (effective + 0.12 + 0.11 / effective) * statistic
    return statistic, kolmogorov_q(lam)


def _nonempty_table(table: np.ndarray) -> np.ndarray:
    """Drop all-zero rows and columns so degrees of freedom reflect real categories."""
    table = np.asarray(table, dtype=float)
    if table.ndim != 2:
        raise ValueError("table must be two-dimensional")
    table = table[table.sum(axis=1) > 0]
    return table[:, table.sum(axis=0) > 0]


def chi2_contingency(table: np.ndarray) -> tuple[float, float, int]:
    """Chi-square statistic, p-value and degrees of freedom for a table."""
    table = _nonempty_table(np.asarray(table, dtype=float))
    total = float(table.sum())
    if total <= 0:
        return 0.0, 1.0, 0
    row_sums = table.sum(axis=1, keepdims=True)
    column_sums = table.sum(axis=0, keepdims=True)
    expected = (row_sums @ column_sums) / total
    mask = expected > 0
    statistic = float(((table[mask] - expected[mask]) ** 2 / expected[mask]).sum())
    dof = max(0, (table.shape[0] - 1) * (table.shape[1] - 1))
    return statistic, chi2_sf(statistic, dof), dof


def cramers_v(table: np.ndarray) -> tuple[float, float, int]:
    """Bias-corrected Cramér's V together with the chi-square p-value."""
    table = _nonempty_table(np.asarray(table, dtype=float))
    statistic, p_value, dof = chi2_contingency(table)
    total = float(table.sum())
    rows, columns = table.shape
    if total <= 1 or rows < 2 or columns < 2:
        return 0.0, p_value, dof
    phi2 = statistic / total
    phi2_corrected = max(0.0, phi2 - (rows - 1) * (columns - 1) / (total - 1))
    rows_corrected = rows - (rows - 1) ** 2 / (total - 1)
    columns_corrected = columns - (columns - 1) ** 2 / (total - 1)
    denominator = min(rows_corrected - 1, columns_corrected - 1)
    if denominator <= 0:
        return 0.0, p_value, dof
    return _clamp01(math.sqrt(phi2_corrected / denominator)), p_value, dof


def eta_squared(groups: list[np.ndarray]) -> tuple[float, float] | None:
    """Correlation ratio between a numeric variable and a grouping."""
    cleaned = [np.asarray(group, dtype=float) for group in groups]
    cleaned = [group[np.isfinite(group)] for group in cleaned]
    cleaned = [group for group in cleaned if len(group) > 0]
    if len(cleaned) < 2:
        return None
    all_values = np.concatenate(cleaned)
    n = len(all_values)
    if n <= len(cleaned):
        return None
    grand_mean = float(all_values.mean())
    total_ss = float(((all_values - grand_mean) ** 2).sum())
    if total_ss == 0.0:
        return None
    between_ss = sum(len(group) * (float(group.mean()) - grand_mean) ** 2 for group in cleaned)
    eta2 = _clamp01(between_ss / total_ss)
    df1 = len(cleaned) - 1
    df2 = n - len(cleaned)
    if df2 <= 0:
        return eta2, 1.0
    if eta2 >= 1.0:
        return eta2, 0.0
    if eta2 <= 0.0:
        return eta2, 1.0
    f_statistic = (eta2 / df1) / ((1.0 - eta2) / df2)
    return eta2, f_p_right_tail(f_statistic, df1, df2)


def population_stability_index(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI between two aligned proportion vectors, with epsilon smoothing."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        raise ValueError("expected and actual must be aligned")
    if expected.size == 0:
        return 0.0
    epsilon = 1e-6
    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)
    expected = expected / expected.sum()
    actual = actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def total_variation_distance(expected: np.ndarray, actual: np.ndarray) -> float:
    """Half the L1 distance between two aligned proportion vectors."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        raise ValueError("expected and actual must be aligned")
    if expected.size == 0:
        return 0.0
    return float(0.5 * np.abs(expected - actual).sum())


def strength_label(value: float, thresholds: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)) -> str:
    """Human-readable strength for an absolute effect size in [0, 1]."""
    magnitude = abs(value)
    if magnitude < thresholds[0]:
        return "negligible"
    if magnitude < thresholds[1]:
        return "weak"
    if magnitude < thresholds[2]:
        return "moderate"
    if magnitude < thresholds[3]:
        return "strong"
    return "very strong"


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0 if math.isnan(value) else float(value > 0)
    return max(0.0, min(1.0, value))
