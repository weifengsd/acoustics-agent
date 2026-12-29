"""Complex modal normalization permits a sign, not an arbitrary phase gauge."""
import numpy as np
import pytest

from pyacoustics.solvers.kraken.modes import _normalize_mode, _normalize_complex_mode_with_boundary


def norm(phi,h=1.):
    squared=phi**2
    return h*(.5*squared[0]+squared[1:-1].sum()+.5*squared[-1])


@pytest.mark.parametrize("kind",["volume","boundary"])
def test_complex_bilinear_norm_is_one_after_orientation(kind):
    phi=np.asarray([0.,1.+.1j,2.+.7j,.5-.2j,0.],complex)
    if kind=="volume":
        actual=_normalize_mode(phi,1.,np.ones(5))
    else:
        actual=_normalize_complex_mode_with_boundary(phi,1.,np.ones(5),.1+.001j,2*np.pi*100.,
            0,1800.,1.8,0,0.,0.,0.,1500.,1.,1500.,1.,None,None,0.,1.,0.,0.,0.)
    np.testing.assert_allclose(norm(actual),1.+0.j,rtol=1e-12,atol=1e-12)


def test_arbitrary_input_phase_does_not_change_normalized_modal_product():
    phi=np.asarray([0.,1.+.1j,2.+.7j,.5-.2j,0.],complex)
    base=_normalize_mode(phi,1.,np.ones(5))
    for theta in [-2.,-.4,.8,2.5]:
        moved=_normalize_mode(phi*np.exp(1j*theta),1.,np.ones(5))
        np.testing.assert_allclose(np.outer(moved,moved),np.outer(base,base),rtol=1e-12,atol=1e-12)


def test_at_linear_complex_speed_is_conjugated_not_reciprocal():
    from pyacoustics.solvers.kraken.core import complex_sound_speed, attenuation_db_per_wavelength_to_beta
    beta=attenuation_db_per_wavelength_to_beta(.5)
    actual=complex_sound_speed(1500.,.5)
    assert actual.real==1500.
    assert actual.imag==-1500.*beta


def test_field_green_phase_is_derived_from_at_not_fitted():
    from pyacoustics.solvers.kraken.field import compute_field
    modes=np.asarray([[0.,1.,0.]])
    roots=np.asarray([.2**2+0j])
    args=(modes,roots,np.asarray([0.,50.,100.]),np.asarray([100.,1000.]),50.,np.asarray([50.]))
    legacy=compute_field(*args,return_pressure=True,phase_convention="legacy-native")
    current=compute_field(*args,return_pressure=True)
    np.testing.assert_allclose(current,legacy*np.exp(-.75j*np.pi),rtol=1e-14)
    np.testing.assert_allclose(abs(current),abs(legacy),rtol=1e-14)


def test_complex_neville_extrapolation_keeps_imaginary_terms():
    from pyacoustics.solvers.kraken.roots import neville_extrapolation
    continuum=np.asarray([.2+.01j,.1+.02j])
    error=np.asarray([.003+.001j,.004+.002j])
    sequences=[continuum+error/m**2 for m in [1,2,4]]
    np.testing.assert_allclose(neville_extrapolation(sequences,[1,2,4]),continuum,rtol=1e-13)


def test_lossy_root_mesh_control_extrapolates_complex_roots():
    from tools.audit_kraken_complex_norm import scenario, analytic_poles
    from pyacoustics.solvers.kraken import PyKraken
    config=scenario()
    config.solver.n_mesh_points=100
    config.solver.mesh_multiplier=[1,2,4]
    result=PyKraken(config).run_normal_modes()
    waves=np.sqrt(result["complex_roots"])
    analytic,_,_=analytic_poles(waves,100.,.1,.5,[25.,50.,75.])
    assert np.max(abs(waves-analytic))<1e-7


def test_profile_alignment_cannot_rotate_bilinear_normalized_modes():
    from pyacoustics.solvers.kraken.field import align_adiabatic_mode_phases
    depths=np.arange(5.)
    first=_normalize_mode(np.asarray([0.,1.+.1j,2.+.7j,.5-.2j,0.]),1.,np.ones(5))[None,:]
    second=_normalize_mode(np.asarray([0.,.9+.3j,1.8+.8j,.6-.1j,0.]),1.,np.ones(5))[None,:]
    aligned,factors=align_adiabatic_mode_phases([first,second],[depths,depths],bilinear_normalized=True)
    np.testing.assert_allclose(norm(aligned[1][0]),1.+0j,rtol=1e-12,atol=1e-12)
    assert factors[1,0] in (-1.,1.)


def test_mode_diagnostic_grid_preserves_physical_medium_strategy():
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.kraken.tl_parity import _with_mode_diagnostics_grid
    config=next(c.config for c in canonical_kraken_benchmark_cases() if c.name=="kraken-layered-lossy-elastic-grid")
    assert config.solver.acoustic_media_model=="auto"
    exported=_with_mode_diagnostics_grid(config,np.asarray([800.,1800.,4200.]))
    assert exported.solver.acoustic_media_model=="auto"
    assert [p.density for p in exported.environment.ssp.data]==[p.density for p in config.environment.ssp.data]


@pytest.mark.parametrize("array_input",[False,True])
def test_mode_diagnostic_grid_includes_source_without_mutating_receivers(array_input):
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.kraken.tl_parity import _with_mode_diagnostics_grid
    config=next(c.config for c in canonical_kraken_benchmark_cases() if c.name=="kraken-layered-lossy-elastic-grid")
    receiver_depths=list(config.geometry.receivers.depths)
    source_depths=list(config.geometry.source.depths)
    if array_input:
        config.geometry.receivers.depths=np.asarray(receiver_depths)
        config.geometry.source.depths=np.asarray(source_depths)
    exported=_with_mode_diagnostics_grid(config,np.asarray([800.,1800.,4200.]))
    assert exported.geometry.receivers.depths==sorted(set(receiver_depths+source_depths))
    assert 75. in exported.geometry.receivers.depths
    np.testing.assert_array_equal(config.geometry.receivers.depths,receiver_depths)


def test_at_export_preserves_auto_density_interfaces_and_single_override(tmp_path):
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=next(c.config for c in canonical_kraken_benchmark_cases() if c.name=="kraken-layered-lossy-elastic-grid")
    path=tmp_path/"case.env"
    generate_at_kraken_env(config,path)
    text=path.read_text()
    assert text.splitlines()[2]=="3"
    for marker in ["300 0.0 45.0", "434 0.0 110.0", "866 0.0 240.0"]:
        assert marker in text
    assert 300 + 434 + 866 == config.solver.n_mesh_points
    config.solver.acoustic_media_model="single"
    generate_at_kraken_env(config,path)
    assert path.read_text().splitlines()[2]=="1"


@pytest.mark.parametrize("interpolation",["spline","pchip"])
def test_at_export_rejects_rebuilding_global_spline_per_density_layer(tmp_path,interpolation):
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=next(c.config for c in canonical_kraken_benchmark_cases() if c.name=="kraken-layered-lossy-elastic-grid")
    config.environment.ssp.type=interpolation
    with pytest.raises(NotImplementedError,match="global SSP"):
        generate_at_kraken_env(config,tmp_path/"case.env")


def test_bilinear_volume_norm_counts_each_interface_side_separately():
    from pyacoustics.solvers.kraken.modes import _media_density
    starts=np.asarray([0,2,4])
    ends=np.asarray([2,4,6])
    densities=np.asarray([1.,1.4,1.9])
    phi=np.asarray([0.,.2+.1j,1.+.4j,.8+.1j,.7-.1j,.2+.2j,0.])
    weighted=_media_density(7,starts,ends,densities)
    actual=_normalize_mode(phi,.5,weighted)
    independent=sum(np.trapezoid(actual[a:b+1]**2,dx=.5)/rho for a,b,rho in zip(starts,ends,densities))
    np.testing.assert_allclose(independent,1.+0j,rtol=1e-13,atol=1e-13)


@pytest.mark.parametrize("value",[1.+.1j,1.-.1j,-1.+.1j,-1.-.1j,-1.+0j])
def test_pekeris_branch_is_conjugate_of_at_not_always_principal(value):
    from pyacoustics.solvers.kraken.core import pekeris_root
    at_argument=np.conj(value)
    at_root=np.sqrt(at_argument) if at_argument.real>=0 else 1j*np.sqrt(-at_argument)
    np.testing.assert_allclose(pekeris_root(value),np.conj(at_root),rtol=1e-14)
    np.testing.assert_allclose(pekeris_root(value)**2,value,rtol=1e-14)


@pytest.mark.parametrize("imaginary",[-.001,-1e-16])
def test_complex_refinement_rejects_growth_but_tolerates_machine_noise(monkeypatch,imaginary):
    import pyacoustics.solvers.kraken as kraken_module
    from tools.audit_kraken_complex_norm import scenario
    config=scenario()
    model=kraken_module.PyKraken(config)
    monkeypatch.setattr(kraken_module,"secant_search_roots_media_complex",lambda *args,**kwargs:np.asarray([.1+1j*imaginary]))
    def refine():
        return model._refine_complex_roots(np.asarray([.1+.001j]),1.,np.asarray([1500.,1500.]),
            np.asarray([.1,.1]),2,1800.,1.8,0,np.asarray([0]),np.asarray([1]),np.asarray([1.]),0.,.5,0.)
    if imaginary==-.001:
        with pytest.raises(RuntimeError,match="growing modes"):
            refine()
    else:
        np.testing.assert_array_equal(refine(),[.1+0j])
