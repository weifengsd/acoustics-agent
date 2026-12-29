"""Complete phase counts, two-sided states and complex fluid normalization."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import hankel2

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.benchmarks.ramgeo_convergence import pekeris_fluid_roots
from pyacoustics.models import _snap_environment
from pyacoustics.solvers.snap import solve_snap_modes,snap_modal_field


def environment(loss=.5):
    e=_snap_environment(ocean_case("pekeris100"),1000)
    e.attenuation[2]=loss;e.implicit_water_absorption=False
    return e


def test_phase_count_finds_all_roots_even_in_a_three_point_scan():
    e=environment(0.)
    modes=solve_snap_modes(e,100.,maximum_step=.5,scan_points=3,mode_policy="physical")
    exact=pekeris_fluid_roots(100.,200.,1500.,1800.,1.8,0.).real
    assert modes.count==modes.total_mode_count==15
    np.testing.assert_allclose(modes.horizontal_wavenumbers,exact,rtol=1e-12,atol=1e-13)
    assert np.max(modes.matching_residuals)<1e-9


def test_lossless_modes_include_the_exact_halfspace_energy():
    e=environment(0.)
    m=solve_snap_modes(e,100.,maximum_step=.5,scan_points=1000,mode_policy="physical")
    for i,k in enumerate(m.horizontal_wavenumbers):
        q=np.sqrt((2*np.pi*100/1500)**2-k*k)
        decay=np.sqrt(k*k-(2*np.pi*100/1800)**2)
        norm=100-np.sin(400*q)/(4*q)+np.sin(200*q)**2/(2*1.8*decay)
        exact=(-1)**i*np.sin(q*m.water_depths)/np.sqrt(norm)
        np.testing.assert_allclose(m.mode_shapes[i],exact,rtol=1e-10,atol=1e-11)
    np.testing.assert_allclose(m.attenuation,0,atol=1e-15)


def test_uniform_coarse_layer_norm_does_not_alias_many_vertical_cycles():
    e=environment(0.)
    m=solve_snap_modes(e,100.,maximum_step=200.,scan_points=1000,mode_policy="physical")
    # The one-cell profile is exact; quadrature must resolve every mode inside it.
    for i,k in enumerate(m.horizontal_wavenumbers):
        q=np.sqrt((2*np.pi*100/1500)**2-k*k);g=np.sqrt(k*k-(2*np.pi*100/1800)**2)
        norm=100-np.sin(400*q)/(4*q)+np.sin(200*q)**2/(2*1.8*g)
        np.testing.assert_allclose(m.mode_shapes[i,-1],(-1)**i*np.sin(q*200)/np.sqrt(norm),rtol=1e-9,atol=1e-10)


def test_complex_pekeris_roots_and_bilinear_modes_match_analytic_dispersion():
    e=environment()
    m=solve_snap_modes(e,100.,maximum_step=.5,scan_points=1000,mode_policy="physical")
    exact=pekeris_fluid_roots(100.,200.,1500.,1800.,1.8,.5).conjugate()
    np.testing.assert_allclose(m.complex_wavenumbers,exact,rtol=1e-10,atol=1e-12)
    kw=2*np.pi*100/1500;kb=2*np.pi*100/1800*(1-1j*.5/(40*np.pi*np.log10(np.e)))
    for i,k in enumerate(exact):
        q=np.sqrt(kw*kw-k*k);decay=np.sqrt(k*k-kb*kb)
        norm=100-np.sin(400*q)/(4*q)+np.sin(200*q)**2/(2*1.8*decay)
        shape=(-1)**i*np.sin(q*m.water_depths)/np.sqrt(norm)
        # A bilinear normalization leaves only an irrelevant whole-mode sign.
        if np.vdot(shape,m.mode_shapes[i]).real<0:shape=-shape
        np.testing.assert_allclose(m.mode_shapes[i],shape,rtol=1e-8,atol=1e-10)
    assert np.all(m.attenuation>0)


def test_physical_field_is_the_exact_hankel_pole_sum_without_phase_fit():
    e=environment()
    m=solve_snap_modes(e,100.,maximum_step=1.,scan_points=1000,mode_policy="physical")
    sources=m.amplitudes(e.source_depths)[:,0]
    receivers=m.amplitudes(e.receiver_depths)
    expected=np.stack([np.sum(1j*np.pi*(sources*receivers[:,i])[:,None]*
        hankel2(0,m.complex_wavenumbers[:,None]*e.receiver_ranges),axis=0) for i in range(len(e.receiver_depths))])
    np.testing.assert_allclose(snap_modal_field(e,m),expected,rtol=1e-12,atol=1e-13)


def test_complex_eigenfunctions_are_not_conjugated_with_source_spectrum():
    from dataclasses import replace
    e=environment();e.source_depths=np.array([50.,100.])
    e.options=replace(e.options,multiple_source_spectrum=True)
    e.source_spectrum=np.array([[1.+2j,.5-.25j]])
    m=solve_snap_modes(e,100.,maximum_step=1.,scan_points=1000,mode_policy="physical")
    sources=m.amplitudes(e.source_depths)@np.conjugate(e.source_spectrum[0])
    receivers=m.amplitudes(e.receiver_depths)
    expected=np.stack([np.sum(1j*np.pi*(sources*receivers[:,i])[:,None]*
        hankel2(0,m.complex_wavenumbers[:,None]*e.receiver_ranges),axis=0) for i in range(len(e.receiver_depths))])
    np.testing.assert_allclose(snap_modal_field(e,m),expected,rtol=1e-12,atol=1e-13)


def test_modal_group_velocities_match_the_analytic_frequency_derivative():
    e=environment()
    m=solve_snap_modes(e,100.,maximum_step=.5,scan_points=1000,mode_policy="physical")
    df=.001
    plus=pekeris_fluid_roots(100+df,200.,1500.,1800.,1.8,.5).conjugate()
    minus=pekeris_fluid_roots(100-df,200.,1500.,1800.,1.8,.5).conjugate()
    group=1/((plus-minus)/(4*np.pi*df)).real
    np.testing.assert_allclose(m.group_velocities,group,rtol=2e-7,atol=1e-3)


def test_legacy_default_retains_real_mode_shapes_and_implicit_water_loss():
    e=environment(0.);e.implicit_water_absorption=True
    m=solve_snap_modes(e,100.,maximum_step=1.,scan_points=1000)
    explicit=solve_snap_modes(e,100.,maximum_step=1.,scan_points=1000,mode_policy="legacy")
    assert m.mode_policy=="legacy" and m.complex_wavenumbers is None
    assert not np.iscomplexobj(m.mode_shapes) and np.all(m.attenuation>0)
    np.testing.assert_array_equal(m.mode_shapes,explicit.mode_shapes)


def test_mode_limit_is_reported_without_claiming_the_spectrum_is_complete():
    e=environment(0.);e.maximum_modes=3
    m=solve_snap_modes(e,100.,maximum_step=1.,scan_points=1000,mode_policy="physical")
    assert m.count==3 and m.total_mode_count==15


@pytest.mark.parametrize("kwargs",[{"frequency":float("nan")},{"frequency":float("inf")},
    {"maximum_step":float("inf")},{"scan_points":2},{"scan_points":3.5}])
def test_invalid_numerical_inputs_are_not_silently_turned_into_empty_modes(kwargs):
    kwargs=dict(kwargs)
    frequency=kwargs.pop("frequency",100.)
    with pytest.raises(ValueError):solve_snap_modes(environment(),frequency,mode_policy="physical",**kwargs)


@pytest.mark.parametrize("field",["roughness","bottom_shear_speed"])
def test_unsupported_physical_boundary_does_not_silently_use_legacy_loss(field):
    e=environment()
    if field=="roughness":e.roughness[0]=1.
    else:e.bottom_shear_speed=100.
    with pytest.raises(ValueError,match="smooth fluid"):
        solve_snap_modes(e,100.,maximum_step=1.,scan_points=1000,mode_policy="physical")
