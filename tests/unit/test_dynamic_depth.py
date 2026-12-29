"""Independent halfspace, density interface and tridiagonal flux references."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from numba import get_num_threads
from pyacoustics.solvers.dynamic_depth import prepare_dynamic_depth, prepare_cf4_dynamic_depth


@pytest.mark.parametrize('q', [.1-.002j, .4-.002j, .6-.002j, 0.])
@pytest.mark.parametrize('rho', [1., 1.8])
def test_homogeneous_halfspace_matches_analytic_green(q, rho):
    k=.4+.005j;faces=np.linspace(0.,100.,81);depths=np.array([20.,30.,80.,100.])
    plan=prepare_dynamic_depth(faces,np.full(80,k*k),np.full(80,rho),30.,rho,depths,k*k,rho)
    before=get_num_threads();actual,info=plan.solve([q],threads=1)
    assert get_num_threads()==before
    alpha=np.sqrt(k*k-q*q)
    expected=1j/(2*alpha)*(np.exp(1j*alpha*abs(depths-30.))-np.exp(1j*alpha*(depths+30.)))
    np.testing.assert_allclose(actual[:,0],expected,rtol=2e-10,atol=2e-11)
    assert info['maximum_linear_residual']<1e-9


def test_uniform_cf4_equals_exact_constant_cells_and_preserves_repeat_axis():
    k=.4+.005j;faces=np.linspace(0.,100.,41);rho=1.
    plan=prepare_cf4_dynamic_depth(faces,lambda z:np.ones_like(z),lambda z:k*k+0*z,
        30.,rho,[20.,80.,20.],k*k,rho)
    one,_=plan.solve([.1-.002j,.4-.002j],threads=1)
    four,_=plan.solve([.1-.002j,.4-.002j],threads=4)
    np.testing.assert_array_equal(one,four)
    np.testing.assert_array_equal(one[0],one[2])


def test_density_interface_matches_independent_flux_formula():
    q=.2-.002j;k1=.4+.005j;k2=.45+.01j;faces=np.arange(0.,101.,2.5)
    potential=np.where(faces[:-1]<50.,k1*k1,k2*k2);rho=np.where(faces[:-1]<50.,1.,1.8)
    plan=prepare_dynamic_depth(faces,potential,rho,30.,1.,[20.,40.,50.],k2*k2,1.8)
    actual,_=plan.solve([q],threads=1)
    a=np.sqrt(k1*k1-q*q);flux=1j*np.sqrt(k2*k2-q*q)/1.8;depths=np.array([20.,40.,50.])
    left=np.sin(a*np.minimum(depths,30.))/a
    right=np.cos(a*(np.maximum(depths,30.)-50.))+flux*np.sin(a*(np.maximum(depths,30.)-50.))/a
    denominator=np.cos(a*50.)-flux*np.sin(a*50.)/a
    np.testing.assert_allclose(actual[:,0],left*right/denominator,rtol=2e-10,atol=2e-11)


def test_zero_local_vertical_wavenumber_keeps_analytic_cell_limit():
    k=.4;faces=np.arange(0.,101.,2.5)
    plan=prepare_dynamic_depth(faces,np.full(40,k*k),np.ones(40),30.,1.,[20.,80.],k*k,1.)
    field,_=plan.solve([k],threads=1)
    np.testing.assert_allclose(field[:,0],[20.,30.],rtol=1e-11,atol=1e-11)


def test_selected_munk_green_matches_independent_scipy_dynamic_stiffness():
    path=Path(__file__).resolve().parents[2]/'reports/munk_spectral_check_2026_10_11/run-check.py'
    spec=importlib.util.spec_from_file_location('dynamic_reference',path);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    from pyacoustics.benchmarks.ocean import ocean_case
    scene=ocean_case('munk50');z=np.array([p.depth for p in scene.environment.ssp.data]);c=np.array([p.c for p in scene.environment.ssp.data])
    omega=2*np.pi*1000;exterior=omega/1800.+1j*(.5*1000/1800*np.log(10)/20);qs=np.array([.1,3.9,4.075,4.15])-2e-5j
    plan=prepare_cf4_dynamic_depth(np.arange(0.,4000.+.625,1.25),lambda x:np.ones_like(x),
        lambda x:(omega/np.interp(x,z,c))**2,100.,1.,[100.,1000.,1300.],exterior**2,1.8)
    field,_=plan.solve(qs,threads=1)
    expected=np.array([ref.dynamic_green(q,1000.,1.25,[100.,1000.,1300.],100.,z,c,exterior,1.8) for q in qs]).T
    np.testing.assert_allclose(field,expected,rtol=1e-8,atol=1e-9)


@pytest.mark.parametrize('q', [[True],[-.1],[.1+.01j],[np.nan]])
def test_unresolved_wavenumbers_refuse(q):
    plan=prepare_dynamic_depth([0.,20.,40.],[.16,.16],[1.,1.],20.,1.,[20.],.16,1.)
    with pytest.raises(ValueError):plan.solve(q,threads=1)


def test_budget_and_fractional_source_identity_refuse():
    with pytest.raises(ValueError,match='exact supplied'):
        prepare_dynamic_depth([0.,20.,40.],[.16,.16],[1.,1.],20.0000001,1.,[20.],.16,1.)
    plan=prepare_dynamic_depth([0.,20.,40.],[.16,.16],[1.,1.],20.,1.,[20.],.16,1.)
    with pytest.raises(MemoryError):plan.solve([.1-.001j],threads=1,max_arrays_mib=1e-6)


def test_cf4_nonconstant_density_does_not_silently_change_equation():
    with pytest.raises(ValueError,match='piecewise-constant density'):
        prepare_cf4_dynamic_depth([0.,20.,40.],lambda z:1+z*.001,lambda z:.16+0*z,
            20.,1.,[20.],.16,1.)
