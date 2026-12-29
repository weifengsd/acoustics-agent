"""Independent continuous-ODE accuracy for canonical c-linear CF4 cells."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.models import IntegrationControls,compile_oast_scenario,create_forward_model
from pyacoustics.forward import RunGrid,ForwardRequest,ForwardCapabilityError
from pyacoustics.schema import ReceiverModel,SSPLayer,SSPModel
from pyacoustics.solvers.oases import _oast_scaled_fluid_state,_oast_acoustic_wavenumber


def scene():
    s=ocean_case('pekeris100');s.environment.bottom.depth=20.
    s.environment.ssp=SSPModel([SSPLayer(0.,1500.),SSPLayer(20.,1540.)],type='c-linear')
    return replace(s,frequency_hz=250.,source=replace(s.source,depths=[5.]),receivers=ReceiverModel([500.,1000.],[10.]),run_grid=RunGrid((500.,1000.),(10.,)))


def test_cf4_transfer_converges_at_fourth_order_to_continuous_depth_ode():
    s=scene();horizontal=.8+.005j;omega=2*np.pi*250
    def rhs(z,y):return np.array([y[1],(horizontal**2-(omega/(1500+2*z))**2)*y[0]])
    reference=solve_ivp(rhs,(0.,20.),np.array([0.,1.],complex),rtol=2e-12,atol=1e-14).y[:,-1]
    errors=[]
    for step in (2.5,1.25,.625,.3125):
        env,_=compile_oast_scenario(s,IntegrationControls(samples=8192,depth_step_m=step,profile_discretization='cf4'))
        acoustic=env.layers[1:];alpha=[np.sqrt(np.array([horizontal])**2-_oast_acoustic_wavenumber(l,250.)**2) for l in acoustic]
        p,f,log=_oast_scaled_fluid_state(acoustic,alpha,20.)
        actual=np.array([p[0],f[0]])*np.exp(log[0]);errors.append(np.linalg.norm(actual-reference)/np.linalg.norm(reference))
    assert errors[0]/errors[1]>12 and errors[1]/errors[2]>12 and errors[2]/errors[3]>12
    assert errors[-1]<2e-8


def test_observation_depths_are_full_cell_boundaries_and_reconstruction_is_declared():
    s=scene();s=replace(s,source=replace(s.source,depths=[5.123]),receivers=ReceiverModel([500.,1000.],[10.789]),run_grid=RunGrid((500.,1000.),(10.789,)))
    env,detail=compile_oast_scenario(s,IntegrationControls(samples=8192,depth_step_m=4.,profile_discretization='cf4'))
    tops=[l.top_depth for l in env.layers[1:]]
    assert 5.123 in tops and 10.789 in tops and detail['maximum_cell_speed_error_mps'] is None
    assert 'CF4' in detail['ssp_discretization']


def test_uniform_column_cf4_is_same_unapproximated_single_water_layer():
    s=ocean_case('pekeris100');options=dict(samples=8192)
    a=create_forward_model('oast',**options).run(s,ForwardRequest.coherent_field())
    b=create_forward_model('oast',profile_discretization='cf4',**options).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(a.pressure,b.pressure)


def test_cf4_cannot_bypass_fluid_cell_count_budget():
    with pytest.raises(ForwardCapabilityError,match='max_fluid_cells'):
        compile_oast_scenario(ocean_case('munk50'),IntegrationControls(vertical_root_storage='streamed',profile_discretization='cf4',max_fluid_cells=10))
