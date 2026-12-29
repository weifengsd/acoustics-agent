import numpy as np
import pytest

from pyacoustics.solvers.kraken.mesh import acoustic_mesh, allocate_acoustic_intervals


def test_budget_and_exact_interfaces_survive_every_multiplier():
    base=None
    for multiplier in [1,2,4]:
        z,starts,ends,rho,steps=acoustic_mesh([0.,45.,110.,240.],[1.,1.01,1.05,1.08],240.,1600,multiplier)
        assert len(z)==1600*multiplier+1
        np.testing.assert_array_equal(z[starts],[0.,45.,110.])
        np.testing.assert_array_equal(z[ends],[45.,110.,240.])
        np.testing.assert_array_equal(rho,[1.,1.01,1.05])
        assert np.all(np.diff(z)>0)
        if base is None:
            base=(z,starts,ends,steps)
        else:
            np.testing.assert_allclose(z[::multiplier],base[0],rtol=0,atol=3e-14)
            np.testing.assert_array_equal(starts,base[1]*multiplier)
            np.testing.assert_array_equal(ends,base[2]*multiplier)
            np.testing.assert_array_equal(steps,base[3]/multiplier)


def test_same_density_does_not_create_a_material_interface():
    z,starts,ends,rho,steps=acoustic_mesh([0.,60.,140.,220.],[1.,1.,1.03,1.06],220.,1000)
    np.testing.assert_array_equal(z[starts],[0.,140.])
    np.testing.assert_array_equal(rho,[1.,1.03])
    assert ends[-1]==1000


def test_at_export_preserves_the_total_budget_and_native_partition(tmp_path):
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    from pyacoustics.solvers.kraken import PyKraken
    case = next(c for c in canonical_kraken_benchmark_cases()
                if c.name == "kraken-nearfield-acoustic-halfspace-grid")
    path = tmp_path / "case.env"
    generate_at_kraken_env(case.config, path)
    lines = path.read_text().splitlines()
    assert "636 0.0 140.0" in lines
    assert "364 0.0 220.0" in lines
    assert "637 0.0 140.0" not in lines
    _, starts, ends, _, _ = PyKraken(case.config)._mesh()
    np.testing.assert_array_equal(ends - starts, [636, 364])
    assert (ends - starts).sum() == case.config.solver.n_mesh_points


@pytest.mark.parametrize("single", [False, True])
def test_export_auto_mesh_zero_retains_at_automatic_selection(tmp_path, single):
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config = scenario()
    config.solver.n_mesh_points = 0
    config.solver.acoustic_media_model = "single" if single else "auto"
    path = tmp_path / "case.env"
    generate_at_kraken_env(config, path)
    assert "0 0.0 100.0" in path.read_text().splitlines()


@pytest.mark.parametrize("intervals", [True, 2.5, -1])
def test_export_invalid_mesh_budget_rejects_before_creating_env(tmp_path, intervals):
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config = scenario()
    config.solver.n_mesh_points = intervals
    path = tmp_path / "case.env"
    with pytest.raises(ValueError, match="non-negative integer"):
        generate_at_kraken_env(config, path)
    assert not path.exists()


def test_export_underbudget_does_not_invent_additional_intervals(tmp_path):
    from pyacoustics.benchmarks.at_presets import canonical_kraken_benchmark_cases
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    case = next(c for c in canonical_kraken_benchmark_cases()
                if c.name == "kraken-nearfield-acoustic-halfspace-grid")
    case.config.solver.n_mesh_points = 1
    path = tmp_path / "case.env"
    with pytest.raises(ValueError, match="each ordered acoustic medium"):
        generate_at_kraken_env(case.config, path)
    assert not path.exists()


def test_interval_allocation_handles_shifted_boundaries_and_is_nested():
    counts = allocate_acoustic_intervals([10., 40., 110.], 127)
    np.testing.assert_array_equal(counts, [39, 88])
    np.testing.assert_array_equal(allocate_acoustic_intervals([10., 40., 110.], 127, 4), counts * 4)


def test_single_medium_retains_uniform_mesh():
    z,starts,ends,rho,steps=acoustic_mesh([0.,70.,160.],[1.,1.03,1.08],160.,600,2,single=True)
    np.testing.assert_array_equal(z,np.linspace(0.,160.,1201))
    np.testing.assert_array_equal(steps,[160/1200])


def test_underbudget_mesh_rejects_instead_of_dropping_a_medium():
    with pytest.raises(ValueError,match="each ordered acoustic medium"):
        acoustic_mesh([0.,45.,110.,240.],[1.,1.01,1.05,1.08],240.,2)


@pytest.mark.parametrize("complex_modes",[False,True])
def test_unequal_steps_preserve_analytic_density_interface_mode(complex_modes):
    from scipy.optimize import brentq
    from pyacoustics.solvers.kraken.core import build_acoustic_matrix
    from pyacoustics.solvers.kraken.roots import bisection_search_roots_media, secant_search_roots_media
    from pyacoustics.solvers.kraken.modes import compute_modes, compute_mode_shapes_complex
    z,starts,ends,rho,steps=acoustic_mesh([0.,30.,100.],[1.,1.5,1.5],100.,127)
    assert steps[0]!=steps[1]
    omega=2*np.pi*50
    h=100/127
    matrix=build_acoustic_matrix(h,omega,np.full(128,1500.))
    arguments=(h,matrix,omega,1,0.,1.,0,starts,ends,rho)
    roots=bisection_search_roots_media(0.,(omega/1500)**2,*arguments,media_h=steps)
    roots=secant_search_roots_media(roots,*arguments,tol=1e-13,media_h=steps)
    if complex_modes:
        modes=compute_mode_shapes_complex(roots.astype(complex),*arguments,media_h=steps)
    else:
        modes,_=compute_modes(roots,h,matrix,omega,1,0.,1.,0,
            media_start=starts,media_end=ends,media_rho=rho,media_h=steps)
    vertical=brentq(lambda m:1.5*np.cos(m*30)*np.cos(m*70)-np.sin(m*30)*np.sin(m*70),
        np.pi/200,np.pi/100,xtol=1e-14)
    factor=np.sin(vertical*30)/np.cos(vertical*70)
    analytic=np.where(z<=30,np.sin(vertical*z),factor*np.cos(vertical*(100-z)))
    normalization=30/2-np.sin(2*vertical*30)/(4*vertical)
    normalization+=factor**2*(70/2+np.sin(2*vertical*70)/(4*vertical))/1.5
    analytic/=np.sqrt(normalization)
    np.testing.assert_allclose(modes[0]**2,analytic**2,rtol=5e-4,atol=2e-7)
    norm=sum(np.trapezoid(modes[0,a:b+1]**2,z[a:b+1])/density for a,b,density in zip(starts,ends,rho))
    np.testing.assert_allclose(norm,1.,rtol=1e-12,atol=1e-12)


def test_fractional_boundaries_conserve_the_integer_budget():
    random=np.random.default_rng(14)
    for count in range(2,12):
        depths=np.concatenate(([0.],np.sort(random.uniform(.1,75.,count-1)),[76.3]))
        densities=1.+np.arange(len(depths))*.03
        z,starts,ends,rho,steps=acoustic_mesh(depths,densities,76.3,61,4)
        assert len(z)==245 and (ends-starts).sum()==244
        np.testing.assert_array_equal(z[starts],depths[:-1])
        np.testing.assert_array_equal(z[ends],depths[1:])


@pytest.mark.parametrize("depths,densities",[([],[]),([0.,0.,100.],[1.,1.,1.]),([0.,100.],[1.,0.])])
def test_invalid_material_mesh_rejects_before_allocation(depths,densities):
    with pytest.raises(ValueError,match="material"):
        acoustic_mesh(depths,densities,100.,400)


@pytest.mark.parametrize("intervals",[0,True,2.5])
def test_invalid_interval_controls_reject_before_division(intervals):
    from tools.audit_kraken_complex_norm import scenario
    from pyacoustics.solvers.kraken import PyKraken
    config=scenario()
    config.solver.n_mesh_points=intervals
    with pytest.raises(ValueError,match="positive integers"):
        PyKraken(config).run_normal_modes()
