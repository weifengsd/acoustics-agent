"""Bound RI march-matrix retention without changing numerical steps."""
from copy import deepcopy
import numpy as np
import pytest
from pyacoustics.solvers.ramgeo_cache import matrix_retention_plan
from pyacoustics.solvers.ramgeo import RamGeoForwardModel
from test_ramgeo_sampling import sampling_solver
from pyacoustics.models import create_forward_model


def test_bounded_cache_eviction_keeps_bitwise_fields_and_exact_receiver_samples():
    solver=sampling_solver();solver.environment.maximum_range=2000.;solver.environment.receiver_range_step=100.
    kwargs=dict(receiver_depths_m=[50.,100.],interface_scheme='nodal-fluid',startup_range_step_m=1.3,startup_range_m=1500.,pade_precision='extended')
    before=solver.predict([100.],**kwargs)
    unbounded=deepcopy(solver.last_run_diagnostics)
    bounded=solver.predict([100.],max_cached_march_matrices=2,max_matrix_state_mib=1.,**kwargs)
    np.testing.assert_array_equal(before,bounded)
    old,new=unbounded['march_matrix_cache'][0],solver.last_run_diagnostics['march_matrix_cache'][0]
    assert old['peak_entries']>2 and new['peak_entries']<=2 and new['evictions']>0
    assert new['peak_retained_upper_bytes']<=1.*2**20
    again=solver.predict([105.],max_cached_march_matrices=2,max_matrix_state_mib=1.,**kwargs)
    assert not np.array_equal(again,bounded)
    np.testing.assert_array_equal(bounded,solver.predict([100.],max_cached_march_matrices=2,max_matrix_state_mib=1.,**kwargs))


def test_byte_budget_limits_entries_and_rejects_before_depth_allocation(monkeypatch):
    from pyacoustics.solvers import ramgeo
    solver=sampling_solver();env=solver.environment
    plan=matrix_retention_plan(env.maximum_depth,env.depth_step,env.pade_terms,None,None)
    limit=plan['per_entry_upper_bytes']*1.5/2**20
    assert matrix_retention_plan(env.maximum_depth,env.depth_step,env.pade_terms,100,limit)['effective_capacity']==1
    monkeypatch.setattr(ramgeo,'build_ramgeo_acoustic_profile',lambda *a,**k:pytest.fail('profile allocated before retention admission'))
    with pytest.raises(MemoryError,match='before depth-grid allocation'):
        solver.predict([100.],max_matrix_state_mib=1e-6)
    assert solver.last_run_diagnostics is None


@pytest.mark.parametrize('value',[0,-1,True,1.5])
def test_cache_count_invalid_on_both_interfaces(value):
    with pytest.raises(ValueError):create_forward_model('ramgeo',max_cached_march_matrices=value)
    with pytest.raises(ValueError):sampling_solver().predict([100.],max_cached_march_matrices=value)


@pytest.mark.parametrize('value',[0.,-1.,True,np.inf,np.nan,1.+0j])
def test_invalid_retention_budget_rejected_by_predict(value):
    with pytest.raises(ValueError):sampling_solver().predict([100.],max_matrix_state_mib=value)
