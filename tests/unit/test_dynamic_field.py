"""Streamed exact-cell field versus independent analytic quadrature."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from pyacoustics.solvers.dynamic_depth import prepare_dynamic_depth
from pyacoustics.solvers.dynamic_field import integrate_dynamic_field, homogeneous_green


def plan(k=.4+.005j):
    return prepare_dynamic_depth(np.linspace(0.,100.,81),np.full(80,k*k),np.ones(80),
        30.,1.,[20.,30.,80.],k*k,1.)


@pytest.mark.parametrize('chunk',[64,257])
def test_homogeneous_field_matches_spherical_image_with_source_depth_receiver(chunk):
    k=.4+.005j;r=np.array([5.,20.,50.]);z=np.array([20.,30.,80.])
    field,info=integrate_dynamic_field(plan(k),r,homogeneous_reference_wavenumber=k,
        maximum_horizontal_wavenumber=.7,contour_depth_per_m=.002,samples=1025,chunk_size=chunk,threads=1)
    direct=np.sqrt(r[None,:]**2+(z[:,None]-30.)**2);image=np.sqrt(r[None,:]**2+(z[:,None]+30.)**2)
    expected=np.exp(1j*k*direct)/direct-np.exp(1j*k*image)/image
    np.testing.assert_allclose(field,expected,rtol=1e-10,atol=1e-11)
    assert not info['full_green_grid_retained'] and not info['infinite_tail_certified']


def test_homogeneous_cutoff_green_keeps_finite_limit():
    np.testing.assert_array_equal(homogeneous_green(np.array([.4+0j]),.4,30.,np.array([20.,80.]),0.)[:,0],[20.,30.])


def test_original_pekeris588_matches_adaptive_analytic_reference():
    from pyacoustics.benchmarks.ocean import ocean_case
    s=ocean_case('pekeris100');k=2*np.pi*100/1500.;outside=2*np.pi*100/1800.+1j*(.5*100/1800.*np.log(10)/20)
    faces=np.arange(0.,201.,5.)
    p=prepare_dynamic_depth(faces,np.full(40,k*k),np.ones(40),50.,1.,s.run_grid.depths_m,outside**2,1.8)
    field,_=integrate_dynamic_field(p,s.run_grid.ranges_m,homogeneous_reference_wavenumber=k,
        maximum_horizontal_wavenumber=.7,contour_depth_per_m=.0001,samples=32769,threads=4)
    path=Path(__file__).resolve().parents[2]/'reports/pe_lower_contour_2026_10_11/analytic-pekeris-adaptive.npz'
    with np.load(path,allow_pickle=False) as z:reference=z['pressure']
    assert field.shape==reference.shape==(3,196)
    assert np.linalg.norm(field-reference)/np.linalg.norm(reference)<1e-6


def test_budget_refuses_before_green_or_radial_allocation(monkeypatch):
    monkeypatch.setattr('pyacoustics.solvers.dynamic_field.jv',lambda *a:pytest.fail('radial array allocated'))
    with pytest.raises(MemoryError):
        integrate_dynamic_field(plan(),[5.],homogeneous_reference_wavenumber=.4+.005j,
            maximum_horizontal_wavenumber=.7,contour_depth_per_m=.002,max_arrays_mib=1e-6)


@pytest.mark.parametrize('parameters',[{'samples':True},{'endpoint_samples':64},{'chunk_size':False},
    {'contour_depth_per_m':-1.},{'homogeneous_reference_wavenumber':.4-.005j}])
def test_invalid_controls_refuse(parameters):
    options={'homogeneous_reference_wavenumber':.4+.005j,'maximum_horizontal_wavenumber':.7,'contour_depth_per_m':.002}
    options.update(parameters)
    with pytest.raises(ValueError):integrate_dynamic_field(plan(),[5.],**options)
