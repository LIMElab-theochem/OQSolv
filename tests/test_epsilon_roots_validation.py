import numpy as np
import pytest

from oqs_pcm.epsilon_roots import RootCell, SearchResult, find_epsilon_roots
from oqs_pcm.dielectric import DielectricModel
from oqs_pcm.epsilon_roots_validation import (
    fourier_integral,
    fourier_pole_comparison,
    validate_fourier_roots,
)


@pytest.mark.parametrize("include_ir", [False, True])
def test_analytic_continuation_matches_the_existing_real_frequency_expression(include_ir):
    model = DielectricModel(np.array([0.2]), np.array([3.]), np.array([0.6]),
                            np.array([0.8]), np.array([0.08]), 1, 1.)

    def expected(z):
        value = 1 + 0.8 * 0.6**2 / (0.6**2 - z**2 - 1j * 0.08 * z)
        return value + 0.2 / (1 - 3j * z) if include_ir else value

    omega = np.array([-1., -0.1, 0., 0.1, 1.])
    np.testing.assert_allclose(model.epsilon(omega, include_ir), expected(omega), atol=1e-14)
    np.testing.assert_allclose(model.epsilon_complex(omega, include_ir),
                               model.epsilon(omega, include_ir), atol=1e-14)
    z = np.array([0.3 - 0.05j, -0.4 - 0.07j, -0.15j])
    np.testing.assert_allclose(model.epsilon_complex(z, include_ir), expected(z), atol=1e-14)


@pytest.mark.parametrize("C", [-2.0, -0.5, 0.0, 0.7, 2.0])
@pytest.mark.parametrize("t", [0.2, 1.0, 3.0])
def test_fourier_residue_sign_and_damped_lorentz_transform(C, t):
    w0, gamma, strength = 0.6, 0.08, 0.3
    epsilon = lambda z: 1 + strength / (w0**2 - z**2 - 1j * gamma * z)
    dielectric_poles = np.roots([1, 1j * gamma, -w0**2])
    search = find_epsilon_roots(epsilon, C, 2.0,
                                poles=tuple((complex(p), 1) for p in dielectric_poles))
    omega = np.sqrt(w0**2 + strength / (1 + C) - gamma**2 / 4)
    exact = 2 * np.pi * strength / ((1 + C) * omega) * np.exp(-gamma * t / 2) * np.sin(omega * t)
    integral = fourier_integral(epsilon, C, 480.0, t=t, atol=1e-10, rtol=0)
    comparison = fourier_pole_comparison(epsilon, C, search, integral.value, t=t)

    assert integral.converged
    assert search.stable
    assert comparison.root_count == 2
    assert not comparison.flags
    np.testing.assert_allclose(comparison.right, exact, atol=1e-8, rtol=0)
    np.testing.assert_allclose(integral.value, exact, atol=3e-5, rtol=0)
    assert comparison.absolute_difference < 3e-5


def test_negative_imaginary_axis_root_contributes_to_fourier_sum():
    a, b, C, t = 0.3, 0.2, 1.0, 0.5
    epsilon = lambda z: 1 + a / (b - 1j * z)
    search = find_epsilon_roots(epsilon, C, 4.0, grid_shift=0.0,
                                poles=((-1j * b, 1),), refinements=3)
    result = fourier_pole_comparison(epsilon, C, search, 0j, t=t)
    p = -1j * (b + a / (1 + C))
    expected = 2 * np.pi * a / (1 + C) * np.exp(-1j * p * t)
    assert result.root_count == 1
    np.testing.assert_allclose(result.roots, [p], atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.right, expected, atol=1e-8, rtol=0)
    assert "negative_imaginary_axis_root" not in result.flags


def test_cutoff_tolerance_width_and_depth_are_varied_independently():
    w0, gamma, strength = 0.6, 0.08, 0.3
    epsilon = lambda z: 1 + strength / (w0**2 - z**2 - 1j * gamma * z)
    poles = tuple((complex(p), 1) for p in np.roots([1, 1j * gamma, -w0**2]))
    result = validate_fourier_roots(epsilon, 0.7, 0.65,
                                    cutoffs=(120., 240.), quadrature_tolerances=(1e-7, 1e-9),
                                    comparison_atol=1e-4, comparison_rtol=0,
                                    poles=poles, refinements=4)
    assert result.quadrature_converged
    assert result.cutoff_converged
    base, wider, deeper, both = result.comparisons
    assert [c.root_count for c in result.comparisons] == [0, 2, 0, 2]
    assert base.search.imag_bounds == wider.search.imag_bounds
    assert base.search.real_bounds == deeper.search.real_bounds
    assert both.search.real_bounds == wider.search.real_bounds
    assert both.search.imag_bounds == deeper.search.imag_bounds
    assert base.search.initial_grid == (48, 12)
    assert wider.search.initial_grid == (96, 12)
    assert deeper.search.initial_grid == (48, 24)
    assert both.search.initial_grid == (96, 24)
    assert all(c.left == base.left for c in result.comparisons)
    assert wider.absolute_difference < 1e-4
    assert base.absolute_difference > 0.5
    assert "fourier_mismatch" in base.flags
    assert result.W == 240


def test_incomplete_or_unstable_cells_are_not_hidden_in_the_comparison():
    epsilon = lambda z: z + 0.045j
    search = find_epsilon_roots(epsilon, 0., 1.)  # Unknown dielectric poles.
    result = fourier_pole_comparison(epsilon, 0., search, 0j)
    assert "unresolved_cells_or_clusters" in result.flags
    assert "unknown_dielectric_pole_orders" in result.flags


def test_a_duplicate_imaginary_root_is_summed_only_once():
    epsilon = lambda z: 1 + 0.3 / (0.2 - 1j * z)
    cell = RootCell((-0.01, 0.01), (-0.36, -0.34), 1, -0.35j, 0.)
    search = SearchResult((cell, cell), (2, 2, 2), True, 1.)
    result = fourier_pole_comparison(epsilon, 1., search, 0j)
    assert result.root_count == 1
    assert "duplicate_root_not_summed_twice" in result.flags
    np.testing.assert_allclose(result.right, 0.3 * np.pi * np.exp(-0.35), atol=1e-8)


def test_clusters_are_reported_as_pending():
    cell = RootCell((-0.01, 0.01), (-0.36, -0.34), 2, None, None)
    search = SearchResult((cell,), (2, 2, 2), True, 1.)
    result = fourier_pole_comparison(lambda z: z, 0., search, 0j)
    assert result.root_count == 0
    assert "unresolved_cells_or_clusters" in result.flags


def test_unconverged_real_axis_cutoff_is_flagged():
    epsilon = lambda z: 1 + 0.3 / (0.2 - 1j * z)
    result = validate_fourier_roots(epsilon, 1., 4., cutoffs=(1., 2.),
                                    poles=((-0.2j, 1),), comparison_atol=1e-12,
                                    comparison_rtol=0, refinements=4)
    assert not result.cutoff_converged
    assert all("real_axis_integral_not_stabilized" in c.flags for c in result.comparisons)


@pytest.mark.parametrize("C", [-1., float("inf"), 1j])
def test_invalid_C_is_rejected(C):
    with pytest.raises(ValueError, match="C"):
        fourier_integral(lambda z: 2 + 0 * z, C, 10.)
