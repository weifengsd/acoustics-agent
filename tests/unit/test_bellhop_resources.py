"""Native beam array-budget admission, metadata and stale-cache protection."""
from dataclasses import asdict
import weakref

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.config import ConfigLoader
from pyacoustics.forward import ForwardRequest, ForwardScenario, NativeBellhopForwardModel
from pyacoustics.models import create_forward_model
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.bellhop.resources import (
    BeamStateBudgetError, beam_state_plan, returned_beam_state_bytes, require_beam_state_budget,
)


def small_config(loss=0.,beam='geometric_hat'):
    config=water_config(loss=loss,beam=beam,step_m=5.)
    config.solver.num_beams=5;config.solver.angles=(-10.,10.)
    config.geometry.receivers.ranges=[100.,250.];config.geometry.receivers.depths=[50.,100.]
    return config


@pytest.mark.parametrize('loss',[0.,.001])
@pytest.mark.parametrize('beam',['geometric_hat','cerveny_cartesian','cerveny_ray_centered'])
def test_retained_array_estimate_matches_actual_numpy_bytes(loss,beam):
    data=PyBellhop(small_config(loss,beam)).run_beam_tracing()
    plan=data['beam_state_plan']
    assert plan['retained_array_bytes']==returned_beam_state_bytes(data)
    assert plan['actual_retained_array_bytes']==plan['retained_array_bytes']
    assert plan['estimated_bytes']>plan['retained_array_bytes']


@pytest.mark.parametrize('value',[0.,-1.,np.nan,np.inf,None,True,'invalid'])
def test_invalid_budget_has_a_named_error(value):
    config=small_config();config.solver.max_beam_state_mib=value
    with pytest.raises(ValueError,match='max_beam_state_mib'):
        PyBellhop(config).run_beam_tracing()


def test_budget_is_checked_before_large_angle_or_state_allocation(monkeypatch):
    config=small_config();config.solver.num_beams=10**9
    solver=PyBellhop(config)
    def forbidden(*args,**kwargs):pytest.fail('Angle fan allocated before budget admission')
    monkeypatch.setattr(np,'linspace',forbidden)
    with pytest.raises(BeamStateBudgetError) as error:
        solver.run_beam_tracing()
    assert error.value.plan['beams']==10**9


def test_large_dense_state_is_rejected_without_ray_tracing(monkeypatch):
    from pyacoustics.solvers.bellhop import core
    config=small_config();config.solver.num_beams=1001;config.solver.step_size=.1
    config.geometry.receivers.ranges=[100000.]
    def forbidden(*args,**kwargs):pytest.fail('Numerical ray trace ran before budget admission')
    monkeypatch.setattr(core,'trace_beam_ray',forbidden)
    with pytest.raises(BeamStateBudgetError) as error:PyBellhop(config).run_beam_tracing()
    assert error.value.plan['estimated_mib']>4096.


def test_exact_budget_boundary_and_explicit_increase():
    plan=beam_state_plan(5,1200,False,False,1.)
    allowed=beam_state_plan(5,1200,False,False,plan['estimated_mib'])
    require_beam_state_budget(allowed)
    with pytest.raises(BeamStateBudgetError):
        require_beam_state_budget(beam_state_plan(5,1200,False,False,np.nextafter(plan['estimated_mib'],0.)))


def test_yaml_schema_preserves_native_budget_control():
    config=small_config();values=asdict(config);values['solver']['max_beam_state_mib']=128.
    loaded=ConfigLoader.from_dict(values)
    assert loaded.solver.max_beam_state_mib==128.


def test_budget_changes_no_valid_numerical_values():
    config=small_config(.001);sim=Simulation(config)
    r=np.asarray(config.geometry.receivers.ranges);z=np.asarray(config.geometry.receivers.depths)
    config.solver.max_beam_state_mib=64.
    sim.compute_coherent_tl(r_grid=r,z_grid=z);first=sim._coherent_pressure_cache[0].copy()
    config.solver.max_beam_state_mib=128.
    sim.compute_coherent_tl(r_grid=r,z_grid=z)
    np.testing.assert_array_equal(first,sim._coherent_pressure_cache[0])


def test_failed_recompute_clears_prior_coherent_pressure_and_plans():
    config=small_config();sim=Simulation(config)
    r=np.asarray(config.geometry.receivers.ranges);z=np.asarray(config.geometry.receivers.depths)
    sim.compute_coherent_tl(r_grid=r,z_grid=z)
    assert sim._coherent_pressure_cache is not None
    config.solver.max_beam_state_mib=.001
    with pytest.raises(BeamStateBudgetError):sim.compute_coherent_tl(r_grid=r,z_grid=z)
    assert sim._coherent_pressure_cache is None and sim._coherent_tl_cache is None
    assert sim._coherent_ray_state_plan_cache==[]


@pytest.mark.parametrize('method,cache',[('compute_incoherent_tl','_incoherent_tl_cache'),('compute_semicoherent_tl','_semicoherent_tl_cache')])
def test_failed_intensity_recompute_clears_its_cache(method,cache):
    config=small_config();sim=Simulation(config)
    r=np.asarray(config.geometry.receivers.ranges);z=np.asarray(config.geometry.receivers.depths)
    getattr(sim,method)(r_grid=r,z_grid=z)
    config.solver.max_beam_state_mib=.001
    with pytest.raises(BeamStateBudgetError):getattr(sim,method)(r_grid=r,z_grid=z)
    assert getattr(sim,cache) is None and sim._intensity_ray_state_plan_cache==[]


@pytest.mark.parametrize('method',['compute_coherent_tl','compute_incoherent_tl','compute_semicoherent_tl'])
def test_previous_source_beam_state_is_released_before_next_solve(monkeypatch,method):
    config=small_config();config.geometry.source.depths=[50.,100.]
    original=PyBellhop.run_beam_tracing;references=[]
    def tracked(self,*args,**kwargs):
        if references:assert references[-1]() is None
        result=original(self,*args,**kwargs)
        references.append(weakref.ref(result['ray_r']))
        return result
    monkeypatch.setattr(PyBellhop,'run_beam_tracing',tracked)
    sim=Simulation(config)
    getattr(sim,method)(r_grid=np.asarray(config.geometry.receivers.ranges),z_grid=np.asarray(config.geometry.receivers.depths))
    assert len(references)==2 and all(ref() is None for ref in references)


def test_standard_adapter_reports_the_budget_and_actual_state_plan():
    config=small_config();model=NativeBellhopForwardModel(config.solver)
    result=model.run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    plans=result.diagnostics['beam_state_plans']
    assert len(plans)==1 and plans[0]['budget_mib']==4096.
    assert plans[0]['actual_retained_array_bytes']==plans[0]['retained_array_bytes']


def test_common_registry_consumes_its_native_budget():
    config=small_config();config.environment.bottom.type='acousto-elastic'
    config.environment.attenuation_units='W'
    config.environment.bottom.c_p=1800.;config.environment.bottom.c_s=0.;config.environment.bottom.density=1.8
    model=create_forward_model('bellhop',max_beam_state_mib=.001)
    with pytest.raises(BeamStateBudgetError):
        model.run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())


def test_failed_automatic_fan_admission_does_not_mutate_beam_count():
    config=small_config();config.solver.num_beams=0;config.solver.max_beam_state_mib=.001
    with pytest.raises(BeamStateBudgetError):PyBellhop(config).run_beam_tracing()
    assert config.solver.num_beams==0


def test_native_budget_does_not_change_at_input_bytes(tmp_path):
    from pyacoustics.solvers.external_io import generate_at_bellhop_env
    config=small_config();first=tmp_path/'first.env';second=tmp_path/'second.env'
    generate_at_bellhop_env(config,first,run_type='C')
    config.solver.max_beam_state_mib=128.
    generate_at_bellhop_env(config,second,run_type='C')
    assert first.read_bytes()==second.read_bytes()


def test_new_state_arrays_cannot_silently_escape_the_budget_catalogue():
    data=PyBellhop(small_config()).run_beam_tracing();data['uncatalogued_array']=np.zeros(3)
    with pytest.raises(ValueError,match='catalogue changed'):returned_beam_state_bytes(data)
