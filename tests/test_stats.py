"""Tests for the hand-rolled statistics.

Reference values come from the closed forms or from published tables, not from
scipy, so a regression in the numerical code fails here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from assay import stats


class TestDistributions:
    def test_gammaincc_matches_exponential(self) -> None:
        assert stats.gammaincc(1.0, 1.0) == pytest.approx(math.exp(-1.0), rel=1e-9)

    def test_chi2_sf_known_critical_value(self) -> None:
        # The 95th percentile of chi-square with 1 dof is 3.841458820694124.
        assert stats.chi2_sf(3.841458820694124, 1) == pytest.approx(0.05, abs=1e-6)

    def test_chi2_sf_degenerate_inputs(self) -> None:
        assert stats.chi2_sf(0.0, 3) == 1.0
        assert stats.chi2_sf(10.0, 0) == 1.0

    def test_t_two_sided_known_critical_value(self) -> None:
        # 1.959963984540054 is the 97.5th percentile of the standard normal.
        assert stats.t_p_two_sided(1.959963984540054, 100_000) == pytest.approx(
            0.05, abs=1e-4
        )

    def test_t_two_sided_symmetric(self) -> None:
        assert stats.t_p_two_sided(2.0, 20) == pytest.approx(
            stats.t_p_two_sided(-2.0, 20)
        )

    def test_f_right_tail_known_value(self) -> None:
        assert stats.f_p_right_tail(3.841458820694124, 1, 100_000) == pytest.approx(
            0.05, abs=1e-4
        )

    def test_betainc_identity(self) -> None:
        assert stats.betainc(2.0, 2.0, 0.5) == pytest.approx(0.5, abs=1e-12)
        assert stats.betainc(2.0, 2.0, 0.0) == 0.0
        assert stats.betainc(2.0, 2.0, 1.0) == 1.0

    def test_kolmogorov_limits(self) -> None:
        assert stats.kolmogorov_q(0.0) == 1.0
        assert stats.kolmogorov_q(10.0) < 1e-10
        assert 0.0 <= stats.kolmogorov_q(1.0) <= 1.0

    def test_distribution_arguments_validated(self) -> None:
        with pytest.raises(ValueError):
            stats.gammaincc(0.0, 1.0)
        with pytest.raises(ValueError):
            stats.betainc(0.0, 1.0, 0.5)


class TestCorrelation:
    def test_pearson_perfect_positive(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = stats.pearson(x, 2.0 * x + 1.0)
        assert result is not None
        assert result.coefficient == pytest.approx(1.0)
        assert result.n == 5

    def test_pearson_perfect_negative(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        result = stats.pearson(x, -x)
        assert result is not None
        assert result.coefficient == pytest.approx(-1.0)
        assert result.p_value == pytest.approx(0.0)

    def test_pearson_known_value(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([1.0, 4.0, 9.0, 16.0])
        result = stats.pearson(x, y)
        assert result is not None
        assert result.coefficient == pytest.approx(0.984374, abs=1e-5)
        assert result.p_value < 0.05

    def test_pearson_ignores_non_finite(self) -> None:
        x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        y = np.array([2.0, 4.0, 6.0, np.inf, 10.0])
        result = stats.pearson(x, y)
        assert result is not None
        assert result.n == 3
        assert result.coefficient == pytest.approx(1.0)

    def test_pearson_rejects_constant_input(self) -> None:
        assert stats.pearson(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])) is None

    def test_pearson_requires_three_points(self) -> None:
        assert stats.pearson(np.array([1.0, 2.0]), np.array([1.0, 2.0])) is None

    def test_pearson_length_mismatch(self) -> None:
        with pytest.raises(ValueError):
            stats.pearson(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))

    def test_spearman_monotonic_non_linear(self) -> None:
        x = np.arange(1.0, 11.0)
        result = stats.spearman(x, x**3)
        assert result is not None
        assert result.coefficient == pytest.approx(1.0)

    def test_spearman_handles_ties(self) -> None:
        x = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
        y = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
        result = stats.spearman(x, y)
        assert result is not None
        assert result.coefficient == pytest.approx(1.0)

    def test_average_ranks_with_ties(self) -> None:
        ranks = stats._average_ranks(np.array([10.0, 20.0, 20.0, 30.0]))
        assert ranks.tolist() == [1.0, 2.5, 2.5, 4.0]


class TestTwoSampleTests:
    def test_ks_identical_samples(self) -> None:
        sample = np.linspace(0.0, 1.0, 100)
        statistic, p_value = stats.ks_2samp(sample, sample)
        assert statistic == pytest.approx(0.0)
        assert p_value == pytest.approx(1.0)

    def test_ks_disjoint_samples(self) -> None:
        low = np.linspace(0.0, 1.0, 200)
        high = np.linspace(10.0, 11.0, 200)
        statistic, p_value = stats.ks_2samp(low, high)
        assert statistic == pytest.approx(1.0)
        assert p_value < 1e-6

    def test_ks_empty_sample(self) -> None:
        statistic, p_value = stats.ks_2samp(np.array([]), np.array([1.0, 2.0]))
        assert math.isnan(statistic)
        assert math.isnan(p_value)

    def test_chi2_independent_table(self) -> None:
        statistic, p_value, dof = stats.chi2_contingency(np.array([[50, 50], [50, 50]]))
        assert statistic == pytest.approx(0.0)
        assert p_value == pytest.approx(1.0)
        assert dof == 1

    def test_chi2_perfect_association(self) -> None:
        statistic, p_value, dof = stats.chi2_contingency(
            np.array([[100, 0], [0, 100]])
        )
        assert statistic == pytest.approx(200.0)
        assert p_value < 1e-6
        assert dof == 1

    def test_chi2_rejects_non_matrix(self) -> None:
        with pytest.raises(ValueError):
            stats.chi2_contingency(np.array([1.0, 2.0]))

    def test_chi2_zero_total(self) -> None:
        statistic, p_value, dof = stats.chi2_contingency(np.zeros((2, 2)))
        assert (statistic, p_value, dof) == (0.0, 1.0, 0)


class TestEffectSizes:
    def test_cramers_v_perfect(self) -> None:
        value, p_value, dof = stats.cramers_v(np.array([[100.0, 0.0], [0.0, 100.0]]))
        assert value == pytest.approx(1.0, abs=1e-6)
        assert p_value < 1e-6
        assert dof == 1

    def test_cramers_v_independent(self) -> None:
        value, _, _ = stats.cramers_v(np.array([[50.0, 50.0], [50.0, 50.0]]))
        assert value == pytest.approx(0.0)

    def test_cramers_v_single_category(self) -> None:
        value, _, _ = stats.cramers_v(np.array([[10.0], [20.0]]))
        assert value == 0.0

    def test_eta_squared_perfect_separation(self) -> None:
        groups = [np.array([1.0, 1.0, 1.0]), np.array([10.0, 10.0, 10.0])]
        outcome = stats.eta_squared(groups)
        assert outcome is not None
        eta2, p_value = outcome
        assert eta2 == pytest.approx(1.0)
        assert p_value == pytest.approx(0.0)

    def test_eta_squared_single_group(self) -> None:
        assert stats.eta_squared([np.array([1.0, 2.0])]) is None

    def test_eta_squared_constant_values(self) -> None:
        assert stats.eta_squared([np.array([1.0, 1.0]), np.array([1.0, 1.0])]) is None

    def test_eta_squared_ignores_non_finite(self) -> None:
        groups = [np.array([1.0, np.nan]), np.array([10.0, 10.0])]
        outcome = stats.eta_squared(groups)
        assert outcome is not None
        assert 0.0 <= outcome[0] <= 1.0


class TestDriftMeasures:
    def test_psi_identical(self) -> None:
        proportions = np.array([0.2, 0.3, 0.5])
        assert stats.population_stability_index(proportions, proportions) == pytest.approx(
            0.0, abs=1e-12
        )

    def test_psi_shift(self) -> None:
        expected = np.array([0.5, 0.5])
        actual = np.array([0.9, 0.1])
        assert stats.population_stability_index(expected, actual) == pytest.approx(
            0.878889, abs=1e-5
        )

    def test_psi_zero_bins_are_smoothed(self) -> None:
        expected = np.array([1.0, 0.0])
        actual = np.array([0.0, 1.0])
        assert math.isfinite(stats.population_stability_index(expected, actual))

    def test_psi_shape_mismatch(self) -> None:
        with pytest.raises(ValueError):
            stats.population_stability_index(np.array([0.5, 0.5]), np.array([1.0]))

    def test_tvd_identical(self) -> None:
        proportions = np.array([0.25, 0.25, 0.5])
        assert stats.total_variation_distance(proportions, proportions) == 0.0

    def test_tvd_shift(self) -> None:
        expected = np.array([0.5, 0.5])
        actual = np.array([0.9, 0.1])
        assert stats.total_variation_distance(expected, actual) == pytest.approx(0.4)

    def test_tvd_shape_mismatch(self) -> None:
        with pytest.raises(ValueError):
            stats.total_variation_distance(np.array([0.5, 0.5]), np.array([1.0]))

    @pytest.mark.parametrize(
        ("value", "label"),
        [
            (0.0, "negligible"),
            (0.2, "weak"),
            (0.4, "moderate"),
            (0.6, "strong"),
            (0.9, "very strong"),
            (-0.9, "very strong"),
        ],
    )
    def test_strength_labels(self, value: float, label: str) -> None:
        assert stats.strength_label(value) == label


class TestCorrelationPayload:
    def test_to_dict_rounds(self) -> None:
        payload = stats.Correlation(0.123456789, 0.000123456789, 30).to_dict()
        assert payload == {"coefficient": 0.123457, "p_value": 0.000123, "n": 30}
