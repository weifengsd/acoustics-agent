import numpy as np
import pytest

from pyacoustics.solvers.kraken.defect import estimate_root_defects


@pytest.mark.parametrize("phase",[0.,.4,1.7])
def test_constant_ideal_waveguide_defect_matches_discrete_dispersion(phase):
    depth=100.
    points=200
    h=depth/points
    vertical=4.5*np.pi/depth
    potential=np.full(points+1,(2*np.pi*100/1500)**2,dtype=complex)
    exact=potential[0]-vertical**2
    finite=potential[0]-4*np.sin(vertical*h/2)**2/h**2
    phi=np.sin(vertical*np.linspace(0,depth,points+1))*np.exp(1j*phase)
    defect=estimate_root_defects([finite],[phi],h,potential,[0],[points],[1.],
        lambda k:(0j,1+0j),lambda k:(1+0j,0j))[0]
    assert abs(finite-defect-exact)<abs(finite-exact)/1000
    assert defect.real>0
    assert abs(defect.imag)<1e-14


def test_fluid_halfspace_defect_converges_without_another_mesh_per_solve():
    from tools.audit_kraken_complex_norm import scenario, analytic_poles
    from pyacoustics.solvers.kraken import PyKraken
    from pyacoustics.solvers.kraken.core import bottom_impedance_complex, complex_sound_speed
    corrected_errors=[]
    for mesh in [100,200,400]:
        config=scenario()
        config.solver.mesh_multiplier=[1]
        config.solver.single_mesh_accuracy="finite-difference"
        config.solver.n_mesh_points=mesh
        raw=PyKraken(config).run_normal_modes()
        roots=raw["complex_roots"]
        omega=2*np.pi*100
        potential=np.full(mesh+1,(omega/complex_sound_speed(1500.,.1))**2)
        bottom=lambda k:bottom_impedance_complex(k,omega,2,1800.,1.8,0.,.5,0.)
        defect=estimate_root_defects(roots,raw["modes"],100/mesh,potential,[0],[mesh],[1.],
            bottom,lambda k:(1+0j,0j))
        exact,_,_=analytic_poles(np.sqrt(roots),100.,.1,.5,[25.,50.,75.])
        error=np.max(abs(np.sqrt(roots-defect)-exact))
        assert error<np.max(abs(np.sqrt(roots)-exact))/20
        corrected_errors.append(error)
    assert corrected_errors[0]/corrected_errors[1]>10
    assert corrected_errors[1]/corrected_errors[2]>10


def test_top_halfspace_boundary_term_has_the_mirrored_sign():
    from tools.audit_kraken_complex_norm import scenario, analytic_poles
    from pyacoustics.solvers.kraken import PyKraken
    from pyacoustics.schema import BoundaryCondition
    from pyacoustics.solvers.kraken.core import top_impedance_complex, complex_sound_speed
    config=scenario()
    config.solver.mesh_multiplier=[1]
    config.solver.n_mesh_points=200
    config.solver.single_mesh_accuracy="finite-difference"
    config.environment.surface=BoundaryCondition("acousto-elastic",depth=0.,c_p=1800.,density=1.8,attenuation_p=.5)
    config.environment.bottom=BoundaryCondition("vacuum",depth=100.)
    raw=PyKraken(config).run_normal_modes()
    roots=raw["complex_roots"]
    omega=2*np.pi*100
    potential=np.full(201,(omega/complex_sound_speed(1500.,.1))**2)
    top=lambda k:top_impedance_complex(k,omega,2,1500.,1.,None,1800.,1.8,0.,.5,0.)
    defect=estimate_root_defects(roots,raw["modes"],.5,potential,[0],[200],[1.],lambda k:(1+0j,0j),top)
    exact,_,_=analytic_poles(np.sqrt(roots),100.,.1,.5,[25.,50.,75.])
    assert np.max(abs(np.sqrt(roots-defect)-exact))<np.max(abs(np.sqrt(roots)-exact))/100


def test_single_mesh_controls_and_diagnostics_preserve_requested_grid():
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.kraken import PyKraken
    config=next(c.config for c in canonical_kraken_benchmark_cases() if c.name=="kraken-layered-lossy-elastic-grid")
    actual=PyKraken(config).run_normal_modes()
    assert config.solver.n_mesh_points==1600 and config.solver.mesh_multiplier==[1]
    assert len(actual["z_bins_mod"])==1601
    assert actual["spatial_accuracy_method"]=="central-difference-defect"
    np.testing.assert_allclose(actual["complex_roots"],actual["spatial_roots"]-actual["root_defects"],rtol=1e-13)
    config.solver.single_mesh_accuracy="finite-difference"
    legacy=PyKraken(config).run_normal_modes()
    assert legacy["spatial_accuracy_method"]=="finite-difference"
    np.testing.assert_array_equal(legacy["root_defects"],np.zeros_like(legacy["complex_roots"]))


def test_invalid_single_mesh_accuracy_rejected_before_solve():
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.kraken import PyKraken
    config=scenario()
    config.solver.single_mesh_accuracy="unknown"
    with pytest.raises(ValueError,match="single_mesh_accuracy"):
        PyKraken(config).run_normal_modes()


def test_equal_speed_density_interface_obeys_independent_analytic_dispersion():
    from pyacoustics.solvers.kraken.core import build_acoustic_matrix
    from pyacoustics.solvers.kraken.roots import bisection_search_roots_media, secant_search_roots_media
    from pyacoustics.solvers.kraken.modes import compute_modes
    omega=2*np.pi*50
    potential_value=(omega/1500)**2
    angle=np.arctan(np.sqrt(1.5))
    vertical=np.asarray([angle,np.pi-angle,np.pi+angle])/50.
    exact=potential_value-vertical**2
    errors=[]
    for mesh in [100,200,400]:
        h=100/mesh
        starts=np.asarray([0,mesh//2])
        ends=np.asarray([mesh//2,mesh])
        densities=np.asarray([1.,1.5])
        matrix=build_acoustic_matrix(h,omega,np.full(mesh+1,1500.))
        args=(h,matrix,omega,1,0.,1.,0,starts,ends,densities)
        roots=bisection_search_roots_media(.0,potential_value,*args)
        roots=secant_search_roots_media(roots,*args,tol=1e-13)[:3]
        modes,_=compute_modes(roots,h,matrix,omega,1,0.,1.,0,
            media_start=starts,media_end=ends,media_rho=densities)
        defect=estimate_root_defects(roots,modes,h,np.full(mesh+1,potential_value),starts,ends,densities,
            lambda k:(0j,1+0j),lambda k:(1+0j,0j))
        error=float(np.max(abs(roots-defect-exact)))
        assert error<np.max(abs(roots-exact))/100
        errors.append(error)
    assert errors[0]/errors[1]>10 and errors[1]/errors[2]>10


def test_auto_reports_unsupported_table_instead_of_silently_claiming_correction():
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.kraken import PyKraken
    config=scenario()
    config.environment.bottom.reflection_table=[(0.,1.,180.),(90.,1.,180.)]
    result=PyKraken(config).run_normal_modes()
    assert result["spatial_accuracy_method"]=="finite-difference"
    assert "reflection-table" in result["root_defect_unavailable_reason"]
    config.solver.single_mesh_accuracy="defect-corrected"
    with pytest.raises(ValueError,match="reflection-table"):
        PyKraken(config).run_normal_modes()


def test_c_linear_material_interpolates_complex_speed_before_building_potential():
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.kraken import PyKraken
    from pyacoustics.solvers.kraken.core import complex_sound_speed, build_acoustic_matrix_complex
    config=scenario()
    config.environment.ssp.type="c-linear"
    config.environment.ssp.data[1].c=1700.
    config.environment.ssp.data[1].attenuation=.5
    model=PyKraken(config)
    depths=np.asarray([0.,25.,50.,75.,100.])
    speeds=np.asarray([model.ssp.evaluate(z)[0] for z in depths])
    losses=model._sample_attenuation(depths,speeds)
    expected=np.asarray([1500.*(1-.1j/(8.6858896*2*np.pi)),1700.*(1-.5j/(8.6858896*2*np.pi))])
    expected=np.interp(depths,[0.,100.],expected)
    np.testing.assert_allclose(build_acoustic_matrix_complex(1.,model.omega,speeds,losses),
        -2+(model.omega/expected)**2,rtol=1e-14)


def test_at_diagnostic_mode_table_covers_expanded_receiver_axis():
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.kraken.tl_parity import _with_mode_diagnostics_grid
    config=scenario()
    config.geometry.receivers.depths=[20.,80.]
    diagnostic=_with_mode_diagnostics_grid(config,np.asarray([100.,1000.]))
    np.testing.assert_array_equal(diagnostic.geometry.receivers.depths,np.linspace(20.,80.,1001))
    assert config.geometry.receivers.depths==[20.,80.]
