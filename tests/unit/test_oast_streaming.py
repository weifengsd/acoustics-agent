"""Root storage policy preserves arithmetic and admits bounded layer counts."""
from dataclasses import replace
import numpy as np
import pytest
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest,ForwardCapabilityError,RunGrid
from pyacoustics.schema import ReceiverModel
from pyacoustics.models import create_forward_model,compile_oast_scenario,IntegrationControls
from pyacoustics.solvers.oases import oast_acoustic_field,_OastStreamingRoots
from pyacoustics.execution import verify_result_receipt


def small_scene(name):
    s=ocean_case(name);r=[1000.,10000.];z=[100.,1000.] if name=='munk50' else [50.,100.]
    return replace(s,receivers=ReceiverModel(r,z),run_grid=RunGrid.from_sequences(r,z))


@pytest.mark.parametrize('name',['pekeris100','munk50'])
@pytest.mark.parametrize('model',['oast','orca'])
def test_streamed_results_are_bitwise_cached_fields_and_policy_has_identity(name,model):
    s=small_scene(name);options=dict(samples=8192,depth_step_m=20.)
    cached=create_forward_model(model,**options).run(s,ForwardRequest.coherent_field())
    streamed=create_forward_model(model,vertical_root_storage='streamed',**options).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(cached.pressure,streamed.pressure)
    np.testing.assert_array_equal(cached.transmission_loss_db,streamed.transmission_loss_db)
    assert verify_result_receipt(streamed)
    assert cached.provenance['execution_receipt']['controls_sha256']!=streamed.provenance['execution_receipt']['controls_sha256']
    assert streamed.diagnostics['runs'][0]['vertical_root_storage']=='streamed'


def test_streamed_policy_does_not_materialize_layer_by_sample_root_table(monkeypatch):
    s=small_scene('munk50');env,_=compile_oast_scenario(s,IntegrationControls(samples=8192,depth_step_m=10.,vertical_root_storage='streamed'))
    calls=[];original=_OastStreamingRoots.__getitem__
    def tracked(self,index):
        result=original(self,index);assert result.ndim==1;calls.append(index);return result
    monkeypatch.setattr(_OastStreamingRoots,'__getitem__',tracked)
    assert np.isfinite(oast_acoustic_field(env,s.frequency_hz)).all() and len(calls)>len(env.layers)


def test_root_budget_is_independent_of_layers_only_for_streamed_policy():
    s=ocean_case('munk50')
    with pytest.raises(ForwardCapabilityError,match='max_spectral_state_mib'):
        compile_oast_scenario(s,IntegrationControls(samples=16384,depth_step_m=5.,max_spectral_state_mib=1.))
    env,detail=compile_oast_scenario(s,IntegrationControls(samples=16384,depth_step_m=5.,max_spectral_state_mib=1.,vertical_root_storage='streamed'))
    assert detail['estimated_spectral_state_mib']==.5 and len(env.layers)>700


def test_streamed_policy_cannot_bypass_layer_object_budget():
    with pytest.raises(ForwardCapabilityError,match='max_fluid_cells'):
        compile_oast_scenario(ocean_case('munk50'),IntegrationControls(depth_step_m=1e-8,vertical_root_storage='streamed'))


def test_unimplemented_streaming_domain_is_rejected_before_depth_propagation():
    s=small_scene('pekeris100');env,_=compile_oast_scenario(s,IntegrationControls(samples=8192,vertical_root_storage='streamed'))
    with pytest.raises(ValueError,match='interior fluid pressure'):oast_acoustic_field(env,100.,component='V')
    env.layers[0].density=1.
    env.layers[0].compressional_speed=1400.
    with pytest.raises(ValueError,match='interior fluid pressure'):oast_acoustic_field(env,100.)
