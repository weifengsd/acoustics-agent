"""Finite contour line elements, outgoing branches and independent images."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import j0

from pyacoustics.solvers.weak_depth import assemble_weak_depth
from pyacoustics.solvers.weak_open import prepare_open_weak_green
from pyacoustics.solvers.weak_contour import solve_lower_weak_green, integrate_lower_weak_field


def operator(k=.4+.005j):
    return assemble_weak_depth(np.linspace(0., 100., 81),
        lambda z: np.ones_like(z), lambda z: k*k+0*z, bottom_boundary='retained')


def analytic_green(k, q, source=30., receivers=np.array([20., 80.])):
    a = np.sqrt(k*k-q*q)
    return 1j/(2*a)*(np.exp(1j*a*abs(receivers-source))-np.exp(1j*a*(receivers+source)))


@pytest.mark.parametrize('q', [0., .1, .4, .6, -.002j, .4-.002j, 3.-.002j])
def test_lower_spectral_green_uses_outgoing_analytic_branch(q):
    k = .4+.005j
    plan = prepare_open_weak_green(operator(k), 30., 1., [20., 80.], k*k, 1.)
    field, residual = solve_lower_weak_green(plan, q)
    np.testing.assert_allclose(field, analytic_green(k, q), rtol=1e-6, atol=2e-8)
    assert residual < 1e-9


@pytest.mark.parametrize('q', [True, -.1, .1+.001j, np.nan, complex(np.inf, 0)])
def test_unresolved_contour_quadrants_are_rejected(q):
    plan = prepare_open_weak_green(operator(), 30., 1., [20., 80.], (.4+.005j)**2, 1.)
    with pytest.raises(ValueError):
        solve_lower_weak_green(plan, q)


def test_all_three_legs_match_independent_finite_real_axis_integral():
    k = .4+.005j
    ranges = np.array([5., 20., 50.])
    reference = quad_vec(lambda q: 2*q*analytic_green(k, q)[:, None]*j0(q*ranges)[None, :],
                         0., 3., epsabs=1e-11, epsrel=1e-11)[0]
    for height in (.002, .01):
        field, info = integrate_lower_weak_field(operator(k), 30., 1., [20., 80.], ranges, k*k, 1.,
            maximum_horizontal_wavenumber=3., contour_depth_per_m=height, samples=4097, endpoint_samples=129)
        assert np.linalg.norm(field-reference)/np.linalg.norm(reference) < 1e-7
        assert len(info['leg_field_l2_norms']) == 3
        assert not info['infinite_tail_certified'] and not info['contour_deformation_certified']


def test_both_caps_are_material_and_cannot_be_omitted():
    k = .4+.005j
    field, info = integrate_lower_weak_field(operator(k), 30., 1., [20., 80.], [5., 20., 50.], k*k, 1.,
        maximum_horizontal_wavenumber=.45, contour_depth_per_m=.01, samples=4097)
    assert info['leg_field_l2_norms'][0]/np.linalg.norm(field) > 1e-4
    assert info['leg_field_l2_norms'][2]/np.linalg.norm(field) > 1e-4


def test_budget_and_contour_growth_refuse_before_preparation(monkeypatch):
    monkeypatch.setattr('pyacoustics.solvers.weak_contour.prepare_open_weak_green',
        lambda *a, **k: pytest.fail('prepared a contour before admission'))
    op = operator()
    with pytest.raises(MemoryError):
        integrate_lower_weak_field(op, 30., 1., [20.], [5.], .16, 1.,
            maximum_horizontal_wavenumber=3., contour_depth_per_m=.01, max_contour_mib=1e-6)
    with pytest.raises(ValueError, match='growth'):
        integrate_lower_weak_field(op, 30., 1., [20.], [50.], .16, 1.,
            maximum_horizontal_wavenumber=3., contour_depth_per_m=1.)


def test_interior_gain_is_rejected_before_contour_execution():
    op = assemble_weak_depth(np.linspace(0., 100., 21), lambda z: np.ones_like(z),
        lambda z: .16-1e-4j+0*z, bottom_boundary='retained')
    with pytest.raises(ValueError, match='passive'):
        integrate_lower_weak_field(op, 30., 1., [20.], [5.], .16+.001j, 1.,
            maximum_horizontal_wavenumber=3., contour_depth_per_m=.001)


def test_homogeneous_subtraction_restores_independent_spherical_field():
    k = .4+.005j
    depths = np.array([20., 30., 80.])
    ranges = np.array([5., 20., 50.])
    field, info = integrate_lower_weak_field(operator(k), 30., 1., depths, ranges, k*k, 1.,
        maximum_horizontal_wavenumber=.7, contour_depth_per_m=.002, samples=1025,
        homogeneous_subtraction_wavenumber=k)
    direct = np.sqrt(ranges[None, :]**2+(depths[:, None]-30.)**2)
    mirror = np.sqrt(ranges[None, :]**2+(depths[:, None]+30.)**2)
    reference = np.exp(1j*k*direct)/direct-np.exp(1j*k*mirror)/mirror
    np.testing.assert_allclose(field, reference, rtol=1e-13, atol=1e-13)
    assert info['gain_or_phase_fit'] is False and info['reference_operator_retained_array_bytes'] > 0
