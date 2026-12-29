"""Compiled depth states, full complex-field agreement and thread restoration."""
from dataclasses import replace
import numpy as np
import pytest
from numba import get_num_threads,config
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import RunGrid,ForwardRequest
from pyacoustics.schema import ReceiverModel
from pyacoustics.models import create_forward_model,compile_oast_scenario,IntegrationControls
from pyacoustics.solvers.oases import _oast_scaled_fluid_depth_states,_OastStreamingRoots,oast_acoustic_field
from pyacoustics.solvers.oast_depth import compiled_depth_states
from pyacoustics.execution import verify_result_receipt


def scene():
    s=ocean_case('munk50');r=[1000.,10000.];z=[100.,111.123,1000.]
    return replace(s,receivers=ReceiverModel(r,z),run_grid=RunGrid.from_sequences(r,z))


@pytest.mark.parametrize('side',[False,True])
def test_compiled_states_match_numpy_interior_interface_and_endpoint(side):
    s=scene();env,_=compile_oast_scenario(s,IntegrationControls(samples=8192,depth_step_m=20.))
    layers=env.layers[1:];horizontal=np.array([.01+2e-5j,.2+2e-5j,.5+2e-5j]);depths=[0.,100.,111.123,1000.,4000.]
    reference=_oast_scaled_fluid_depth_states(layers,_OastStreamingRoots(layers,horizontal,50.),depths,side)
    before=get_num_threads();actual=compiled_depth_states(layers,horizontal,50.,depths,side,threads=1)
    assert get_num_threads()==before
    for z in depths:
        for a,b in zip(actual[z],reference[z]):np.testing.assert_allclose(a,b,rtol=2e-12,atol=2e-12)


def test_thread_counts_retain_fields_and_controls_are_identified():
    s=scene();options=dict(samples=8192,depth_step_m=20.,vertical_root_storage='streamed',reuse_depth_states=True)
    a=create_forward_model('oast',**options).run(s,ForwardRequest.coherent_field())
    one=create_forward_model('oast',depth_kernel='numba',depth_kernel_threads=1,**options).run(s,ForwardRequest.coherent_field())
    four=create_forward_model('oast',depth_kernel='numba',depth_kernel_threads=4,**options).run(s,ForwardRequest.coherent_field())
    np.testing.assert_allclose(one.pressure,a.pressure,rtol=2e-12,atol=2e-14)
    np.testing.assert_array_equal(one.pressure,four.pressure)
    assert verify_result_receipt(four)
    assert one.provenance['execution_receipt']['controls_sha256']!=four.provenance['execution_receipt']['controls_sha256']


def test_unconfigured_kernel_and_excess_thread_capacity_do_not_fall_back():
    s=scene();env,_=compile_oast_scenario(s,IntegrationControls(samples=8192,depth_kernel='numba'))
    with pytest.raises(ValueError,match='requires reuse_depth_states'):oast_acoustic_field(env,50.)
    env.reuse_depth_states=True;env.vertical_root_storage='streamed';env.depth_kernel_threads=config.NUMBA_NUM_THREADS+1
    with pytest.raises(ValueError,match='thread capacity'):oast_acoustic_field(env,50.)


def test_invalid_or_unfilled_state_is_rejected_not_published():
    s=scene();env,_=compile_oast_scenario(s,IntegrationControls(samples=8192))
    with pytest.raises(ValueError,match='outside finite'):compiled_depth_states(env.layers[1:],np.array([.1j]),50.,[-1.])
