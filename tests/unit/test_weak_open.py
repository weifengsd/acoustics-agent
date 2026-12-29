"""Outgoing DtN versus analytic halfspace Green functions, without padding."""
import numpy as np
import pytest
from pyacoustics.solvers.weak_depth import assemble_weak_depth
from pyacoustics.solvers.weak_open import solve_open_weak_green,prepare_open_weak_green,integrate_open_weak_field
from pyacoustics.solvers.weak_field import synthesize_closed_weak_field


def matched(k,horizontal,receivers,source):
    alpha=np.sqrt(k*k-horizontal*horizontal)
    return 1j/(2*alpha)*(np.exp(1j*alpha*abs(receivers-source))-np.exp(1j*alpha*(receivers+source)))


def test_open_green_converges_to_analytic_matched_halfspace():
    k=.4+.005j;source=30.;receivers=np.array([20.,80.]);errors=[]
    for step in (5.,2.5,1.25):
        op=assemble_weak_depth(np.arange(0.,100.+step/2,step),lambda z:np.ones_like(z),lambda z:k*k+0*z,bottom_boundary='retained')
        level=[]
        for horizontal in (.1,.3,.4,.6):
            actual,info=solve_open_weak_green(op,source,1.,receivers,horizontal,k*k,1.)
            reference=matched(k,horizontal,receivers,source)
            level.append(np.linalg.norm(actual-reference)/np.linalg.norm(reference))
            assert info['maximum_linear_residual']<1e-9
        errors.append(max(level))
    assert errors[0]>errors[1]>errors[2] and errors[-1]<1e-6


def test_matched_interface_location_is_not_a_reflecting_boundary():
    k=.4+.005j;fields=[]
    for height in (100.,150.):
        op=assemble_weak_depth(np.arange(0.,height+1.,2.5),lambda z:np.ones_like(z),lambda z:k*k+0*z,bottom_boundary='retained')
        fields.append(solve_open_weak_green(op,30.,1.,[20.,80.],.3,k*k,1.)[0])
    np.testing.assert_allclose(fields[0],fields[1],rtol=0,atol=1e-7)


def test_retained_endpoint_is_not_accepted_as_a_closed_field():
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z,bottom_boundary='retained')
    assert op.mass.shape[0]==len(op.nodes_m)-1
    with pytest.raises(ValueError,match='Dirichlet'):synthesize_closed_weak_field(op,.5,1.,[.7],[1.])


def test_open_budget_refuses_before_band_conversion(monkeypatch):
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z,bottom_boundary='retained')
    monkeypatch.setattr('pyacoustics.solvers.weak_open._to_band',lambda *a:pytest.fail('band allocated before admission'))
    with pytest.raises(MemoryError):solve_open_weak_green(op,.5,1.,[.7],.1,.2,1.,max_solve_mib=1e-6)


@pytest.mark.parametrize('horizontal',[True,-.1,np.nan,1.+0j])
def test_bad_horizontal_coordinate_is_rejected(horizontal):
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z,bottom_boundary='retained')
    with pytest.raises(ValueError):solve_open_weak_green(op,.5,1.,[.7],horizontal,.2,1.)


def test_prepared_plan_reuses_band_conversion(monkeypatch):
    k=.4+.005j;op=assemble_weak_depth(np.linspace(0.,100.,41),lambda z:np.ones_like(z),lambda z:k*k+0*z,bottom_boundary='retained')
    plan=prepare_open_weak_green(op,30.,1.,[20.,80.],k*k,1.)
    monkeypatch.setattr('pyacoustics.solvers.weak_open._to_band',lambda *a:pytest.fail('prepared solve reconverted matrices'))
    for horizontal in (.1,.3,.4,.6):
        pressure,_=plan.solve(horizontal)
        np.testing.assert_allclose(pressure,matched(k,horizontal,np.array([20.,80.]),30.),rtol=1e-5,atol=1e-8)


def test_streamed_integral_matches_independent_spherical_images():
    k=.4+.005j;depths=np.array([20.,80.]);ranges=np.array([5.,20.,50.]);source=30.
    op=assemble_weak_depth(np.linspace(0.,100.,41),lambda z:np.ones_like(z),lambda z:k*k+0*z,bottom_boundary='retained')
    pressure,info=integrate_open_weak_field(op,source,1.,depths,ranges,k*k,1.,maximum_horizontal_wavenumber=3.,samples=2049)
    direct=np.sqrt(ranges[None,:]**2+(depths[:,None]-source)**2)
    mirror=np.sqrt(ranges[None,:]**2+(depths[:,None]+source)**2)
    reference=np.exp(1j*k*direct)/direct-np.exp(1j*k*mirror)/mirror
    assert np.linalg.norm(pressure-reference)/np.linalg.norm(reference)<1e-5
    assert not info['green_grid_retained'] and not info['infinite_tail_or_contour_certified']


def test_field_budget_and_aliasing_refuse_before_band_preparation(monkeypatch):
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z,bottom_boundary='retained')
    monkeypatch.setattr('pyacoustics.solvers.weak_open.prepare_open_weak_green',lambda *a,**k:pytest.fail('plan prepared before input admission'))
    with pytest.raises(MemoryError):integrate_open_weak_field(op,.5,1.,[.7],[1.],.2,1.,maximum_horizontal_wavenumber=1.,max_field_mib=1e-6)
    with pytest.raises(ValueError,match='longest'):integrate_open_weak_field(op,.5,1.,[.7],[10000.],.2,1.,maximum_horizontal_wavenumber=1.,samples=17)
    with pytest.raises(ValueError,match='odd'):integrate_open_weak_field(op,.5,1.,[.7],[1.],.2,1.,maximum_horizontal_wavenumber=1.,samples=18)
