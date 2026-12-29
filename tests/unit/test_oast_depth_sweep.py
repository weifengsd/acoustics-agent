"""Shared depth sweeps preserve independent states and field arithmetic."""
from dataclasses import replace
import numpy as np
import pytest
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import RunGrid,ForwardRequest
from pyacoustics.schema import ReceiverModel
from pyacoustics.models import create_forward_model,compile_oast_scenario,IntegrationControls
from pyacoustics.solvers.oases import (OasesLayer,_oast_scaled_fluid_state,_oast_scaled_fluid_depth_states,oast_acoustic_field)


@pytest.mark.parametrize('side',[False,True])
def test_sweep_states_match_independent_interiors_interfaces_and_endpoints(side):
    layers=[OasesLayer(0.,1500.,0.,0.,0.,1.),OasesLayer(37.,1510.,0.,0.,0.,1.2),OasesLayer(100.,1800.,0.,0.,0.,1.8)]
    horizontal=np.array([.05+.001j,.5+.001j,2.+.001j]);alpha=[np.sqrt(horizontal**2-(.4+i*.02)**2) for i in range(3)]
    points=[0.,13.,37.,59.,99.,100.];states=_oast_scaled_fluid_depth_states(layers,alpha,points,side)
    for z in points:
        for a,b in zip(states[z],_oast_scaled_fluid_state(layers,alpha,z,side)):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('storage',['cached','streamed'])
def test_field_reuse_is_bitwise_equal_with_either_root_storage(storage):
    s=ocean_case('munk50');r=[1000.,10000.];z=[100.,111.123,1000.,1300.]
    s=replace(s,receivers=ReceiverModel(r,z),run_grid=RunGrid.from_sequences(r,z))
    options=dict(samples=8192,depth_step_m=20.,vertical_root_storage=storage)
    a=create_forward_model('oast',**options).run(s,ForwardRequest.coherent_field())
    b=create_forward_model('oast',reuse_depth_states=True,**options).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(a.pressure,b.pressure);np.testing.assert_array_equal(a.transmission_loss_db,b.transmission_loss_db)


def test_depth_cache_budget_rejects_before_sweep_allocation(monkeypatch):
    s=ocean_case('pekeris100');env,_=compile_oast_scenario(s,IntegrationControls(samples=8192,reuse_depth_states=True,max_depth_state_cache_mib=1e-8))
    def forbidden(*a,**k):pytest.fail('sweep allocated before cache admission')
    monkeypatch.setattr('pyacoustics.solvers.oases._oast_scaled_fluid_depth_states',forbidden)
    with pytest.raises(MemoryError,match='max_depth_state_cache_mib'):oast_acoustic_field(env,100.)


def test_bad_reuse_flag_and_unimplemented_velocity_domain_are_explicit():
    with pytest.raises(ValueError):create_forward_model('oast',reuse_depth_states=1)
    env,_=compile_oast_scenario(ocean_case('pekeris100'),IntegrationControls(samples=8192,reuse_depth_states=True))
    with pytest.raises(ValueError,match='interior fluid pressure'):oast_acoustic_field(env,100.,component='H')
