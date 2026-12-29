"""Fine-startup controls, exact receiver events and reusable solve isolation."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from pyacoustics.models import create_forward_model
from pyacoustics.solvers.ramgeo import RamGeoForwardModel
from pyacoustics.solvers.ramgeo import require_finite_ramgeo_field
from test_ramgeo_sampling import sampling_solver


@pytest.mark.parametrize("controls",[
    {"startup_range_step_m":10.}, {"startup_range_m":100.},
    {"startup_range_step_m":float("nan"),"startup_range_m":100.},
    {"startup_range_step_m":-1.,"startup_range_m":100.},
    {"startup_range_step_m":10.,"startup_range_m":5.},
    {"startup_range_step_m":10.,"startup_range_m":100.,"interface_scheme":"legacy"},
])
def test_startup_controls_are_rejected_before_solving(controls):
    with pytest.raises(ValueError):
        create_forward_model("ramgeo",**controls)
    controls={"interface_scheme":"nodal-fluid",**controls}
    with pytest.raises(ValueError,match="startup"):
        sampling_solver().predict([100.],receiver_depths_m=[100.],**controls)


@pytest.mark.parametrize("march_step",[100.,5.])
def test_variable_steps_land_on_receivers_and_startup_switch(monkeypatch,march_step):
    import pyacoustics.solvers.ramgeo as module
    beta=.003
    steps=[];builds=[];factor=np.ones(101)
    monkeypatch.setattr(module,"pade_coefficients",lambda n,ns,op,k0,h,**kw:(np.array([h],complex),np.zeros(1,complex)))
    def build(*args,**kwargs):
        h=float(kwargs["numerator"][0].real)
        builds.append(h)
        return SimpleNamespace(step=h),factor
    monkeypatch.setattr(module,"build_ramgeo_matrices",build)
    monkeypatch.setattr(module,"initialize_ramgeo_field",lambda *a,**k:
        (np.arange(101).astype(complex)*np.exp(1j*beta*k["range_step"]),factor))
    def march(matrix,u):
        steps.append(matrix.step)
        return u*np.exp(1j*beta*matrix.step)
    monkeypatch.setattr(module,"solve_ramgeo_step",march)
    solver=sampling_solver();solver.environment.propagation_range_step=march_step
    result=solver.predict([100.],receiver_depths_m=[100.],interface_scheme="nodal-fluid",
        startup_range_step_m=7.,startup_range_m=125.)
    ranges=np.array([100.,200.])
    expected=20*np.exp(1j*(beta+2*np.pi*100/1500)*ranges)/np.sqrt(ranges)
    np.testing.assert_allclose(result[0,0],expected,rtol=1e-12,atol=1e-12)
    assert set(steps)==({7.,2.,4.,75.} if march_step==100. else {7.,2.,4.,5.})
    assert sum(steps)+7.==200.
    assert sorted(builds)==([2.,4.,7.,75.] if march_step==100. else [2.,4.,5.,7.])


def test_startup_larger_than_march_is_allowed_but_cannot_skip_first_receiver(monkeypatch):
    import pyacoustics.solvers.ramgeo as module
    create_forward_model("ramgeo",range_step_m=5.,startup_range_step_m=7.,startup_range_m=125.)
    monkeypatch.setattr(module,"build_ramgeo_acoustic_profile",lambda *a,**k:pytest.fail("invalid startup allocated a profile"))
    with pytest.raises(ValueError,match="first receiver"):
        sampling_solver().predict([100.],receiver_depths_m=[100.],interface_scheme="nodal-fluid",
            startup_range_step_m=200.,startup_range_m=300.)


def test_first_receiver_remains_exact_with_coarser_startup():
    solver=sampling_solver();solver.environment.propagation_range_step=5.
    kwargs=dict(receiver_depths_m=[50.,100.],interface_scheme="nodal-fluid",startup_range_step_m=10.,startup_range_m=100.)
    coarse_start=solver.predict([100.],**kwargs)
    environment=deepcopy(solver.environment);environment.propagation_range_step=10.
    fixed=RamGeoForwardModel(environment,solver.parameters).predict([100.],receiver_depths_m=[50.,100.],interface_scheme="nodal-fluid")
    np.testing.assert_array_equal(coarse_start[:,:,0],fixed[:,:,0])


def test_all_fine_startup_equals_fixed_fine_march():
    solver=sampling_solver()
    adaptive=solver.predict([100.],receiver_depths_m=[50.,100.],interface_scheme="nodal-fluid",
        startup_range_step_m=10.,startup_range_m=500.)
    environment=deepcopy(solver.environment)
    environment.propagation_range_step=10.
    fixed=RamGeoForwardModel(environment,solver.parameters).predict([100.],receiver_depths_m=[50.,100.],interface_scheme="nodal-fluid")
    np.testing.assert_allclose(adaptive,fixed,rtol=1e-12,atol=1e-12)


def test_repeated_startup_calls_do_not_share_fields_or_matrix_state():
    solver=sampling_solver()
    kwargs=dict(receiver_depths_m=[100.],interface_scheme="nodal-fluid",startup_range_step_m=10.,startup_range_m=150.)
    before=solver.predict([100.],**kwargs)
    changed=solver.predict([105.],**kwargs)
    after=solver.predict([100.],**kwargs)
    np.testing.assert_array_equal(before,after)
    assert not np.allclose(before,changed,rtol=1e-5,atol=1e-12)


@pytest.mark.parametrize("value",[complex(float("nan"),0),complex(0,float("inf")),1e200+0j])
def test_field_guard_stops_before_returning_invalid_pressure(value):
    with pytest.raises(FloatingPointError,match="frequency/range/step/Pade"):
        require_finite_ramgeo_field(np.array([1+0j,value]),50.,20000.,50.,16)
