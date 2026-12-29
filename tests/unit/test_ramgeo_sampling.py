"""Physical node sampling, legacy compatibility and independent PE algebra."""
import numpy as np
import pytest
from dataclasses import replace

from pyacoustics.solvers.legacy.parameters import ParameterSpace,ParameterSpec
from pyacoustics.solvers.ramgeo import (RamGeoEnvironment,RamGeoForwardModel,RamGeoProfile,
    RamGeoProperty,RamGeoAcousticProfile,build_ramgeo_matrices,solve_ramgeo_step,_solve_ramgeo_arrays)


def sampling_environment(ranges=(100.,200.,100.)):
    prop=RamGeoProperty(np.array([0.,500.]),np.array([1500.,1500.]))
    return RamGeoEnvironment(np.array([100.]),100.,*ranges,100.,500.,5.,1,50.,100.,
        1500.,4,1,0.,np.array([0.,1000.]),np.array([200.,200.]),
        [RamGeoProfile(0.,(prop,prop,RamGeoProperty(prop.depths,np.ones(2)),RamGeoProperty(prop.depths,np.zeros(2))))],np.empty(0))


def sampling_solver(ranges=(100.,200.,100.)):
    return RamGeoForwardModel(sampling_environment(ranges),ParameterSpace([ParameterSpec(8,1,100.,100.,1)]))


@pytest.fixture
def identity_march(monkeypatch):
    import pyacoustics.solvers.ramgeo as module
    factor=np.ones(101)
    monkeypatch.setattr(module,"build_ramgeo_matrices",lambda *a,**k:(None,factor))
    monkeypatch.setattr(module,"initialize_ramgeo_field",lambda *a,**k:(np.arange(101).astype(complex),factor))
    monkeypatch.setattr(module,"solve_ramgeo_step",lambda m,u:u)


def test_physical_depths_do_not_inherit_legacy_one_node_offset(identity_march):
    solver=sampling_solver()
    legacy=solver.predict([100.], legacy_depth_offset=True)
    physical=solver.predict([100.],receiver_depths_m=np.arange(50.,101.,5.))
    phase=np.exp(1j*2*np.pi*100/1500*np.array([100.,200.]))/np.sqrt([100.,200.])
    np.testing.assert_allclose(legacy[0],np.arange(9,20)[:,None]*phase)
    np.testing.assert_allclose(physical[0],np.arange(10,21)[:,None]*phase)


def test_first_receiver_at_starter_range_is_sampled(identity_march):
    solver=sampling_solver((100.,100.,100.))
    result=solver.predict([100.],receiver_depths_m=[100.])
    np.testing.assert_allclose(result[0,0,0],20*np.exp(1j*2*np.pi*100/1500*100)/10)


@pytest.mark.parametrize("depths",[[51.],[],[float("nan")],[0.],[600.]])
def test_physical_sampling_rejects_invalid_nodes(depths):
    with pytest.raises(ValueError,match="receiver depths"):
        sampling_solver().predict([100.],receiver_depths_m=depths)


@pytest.mark.parametrize("scheme",["legacy","nodal-fluid"])
def test_factored_pe_step_matches_dense_compact_helmholtz_operator(scheme):
    size=14;dz=2.;k0=.4
    one=np.ones(size);zero=np.zeros(size)
    acoustic=RamGeoAcousticProfile(one,one,one,zero,zero,zero.astype(complex),one,one)
    numerator=np.array([.12+.03j,.01-.04j]);denominator=np.array([.21+.02j,.1-.01j])
    matrices,_=build_ramgeo_matrices(acoustic,bottom_index=7,depth_step=dz,
        reference_wavenumber=k0,numerator=numerator,denominator=denominator,interface_scheme=scheme)
    names=('lower_left','diagonal','upper_right','rhs_left','rhs_diagonal','rhs_right')
    assert all(getattr(matrices,name).flags.f_contiguous if scheme=='nodal-fluid' else getattr(matrices,name).flags.c_contiguous for name in names)
    n=size-2
    diagonal,off=(2/3,1/6) if scheme=="legacy" else (5/6,1/12)
    mass=k0**2*(np.diag(np.full(n,diagonal))+np.diag(np.full(n-1,off),1)+np.diag(np.full(n-1,off),-1))
    lap=(np.diag(np.full(n,-2.))+np.diag(np.ones(n-1),1)+np.diag(np.ones(n-1),-1))/dz**2
    field=np.zeros(size,complex);field[1:-1]=np.linspace(.1,1.2,n)+.2j
    expected=field[1:-1].copy()
    for a,b in zip(numerator,denominator):
        expected=np.linalg.solve(mass+b*lap,(mass+a*lap)@expected)
    np.testing.assert_allclose(solve_ramgeo_step(matrices,field)[1:-1],expected,rtol=1e-12,atol=1e-12)
    alternate=replace(matrices,**{name:np.array(getattr(matrices,name),order='C' if scheme=='nodal-fluid' else 'F') for name in names})
    np.testing.assert_array_equal(solve_ramgeo_step(matrices,field),solve_ramgeo_step(alternate,field))
    args=(field.copy(),matrices.nz,matrices.bottom_index,matrices.lower_left,matrices.diagonal,
          matrices.upper_right,matrices.rhs_left,matrices.rhs_diagonal,matrices.rhs_right)
    np.testing.assert_allclose(_solve_ramgeo_arrays(*args),_solve_ramgeo_arrays.py_func(*args),rtol=1e-13,atol=1e-13)


def test_legacy_adapter_reports_actual_ramgeo_sample_depths():
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    case=load_saga_case("ramgeo",Path(__file__).resolve().parents[2]/"examples/forward_models/ramgeo.dat")
    spec=case.execution_spec()
    np.testing.assert_allclose(spec.receiver_depths_m,case.environment.receiver_depths-case.environment.depth_step)
    np.testing.assert_allclose(spec.metadata["legacy_receiver_depth_labels_m"],case.environment.receiver_depths)
