"""Complex closed spectra: dense residues, independent ODEs and refusal gates."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment,root
from scipy.integrate import solve_ivp

from pyacoustics.solvers.kraken.closed_spectrum import closed_depth_modes
from pyacoustics.solvers.kraken import PyKraken
from pyacoustics.forward import ForwardScenario,ForwardRequest,ForwardOutput,ForwardCapabilityError
from pyacoustics.models import create_forward_model
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_kraken_closed_spectrum import closed_config


def dense_oracle(z,potential,count):
    step=z[1]-z[0]
    operator=np.diag(potential[1:-1]-2/step**2)+np.diag(np.full(len(z)-3,1/step**2),1)+np.diag(np.full(len(z)-3,1/step**2),-1)
    values,vectors=eig(operator)
    index=np.argsort(values.real)[::-1][:count];values=values[index];vectors=vectors[:,index]
    for column in range(count):vectors[:,column]/=np.sqrt(np.dot(vectors[:,column],vectors[:,column])*step)
    full=np.zeros((count,len(z)),complex);full[:,1:-1]=vectors.T
    return values,full


@pytest.mark.parametrize("spread,steps,detour",[(.003,8,0.),(.007,8,0.),(.011,16,.25)])
def test_complex_roots_and_bilinear_residues_match_independent_dense_operator(spread,steps,detour):
    z=np.linspace(0.,100.,129);v=.2+1j*np.linspace(.001,.001+spread,len(z))
    values,phi,mass,diagnostic=closed_depth_modes(z,v,[0],[128],[1.],24,complex_steps=steps,complex_detour=detour)
    expected,basis=dense_oracle(z,v,24)
    rows,columns=linear_sum_assignment(abs(values[:,None]-expected[None,:]))
    np.testing.assert_allclose(values[rows],expected[columns],rtol=0,atol=3e-11)
    # Modal products test both normalization and phase without phase fitting.
    np.testing.assert_allclose(phi[rows,:,None]*phi[rows,None,:],basis[columns,:,None]*basis[columns,None,:],rtol=0,atol=2e-9)
    np.testing.assert_allclose((phi*mass)@phi.T,np.eye(24),rtol=0,atol=1e-8)
    info=diagnostic["complex_continuation"]
    assert max(info["final_residuals"])<=1e-10 and info["halo_branch_count"]==1
    assert not np.allclose((phi.conj()*mass)@phi.T,np.eye(24),atol=1e-4)


def ode_pole(index):
    height=100.;potential=lambda z:.2+1j*(.001+.003*z/height)
    def integrate(value):
        return solve_ivp(lambda z,y:np.array([y[1],(value-potential(z))*y[0]]),(0.,height),np.array([0j,1.+0j]),
            method="DOP853",rtol=2e-12,atol=2e-13,max_step=height/(20*(index+1)),dense_output=True)
    seed=.2-(index*np.pi/height)**2+1j*.0025
    def residual(pair):
        value=integrate(complex(*pair)).y[0,-1];return [value.real,value.imag]
    answer=root(residual,[seed.real,seed.imag],tol=1e-10)
    assert answer.success and np.linalg.norm(residual(answer.x))<1e-9
    return complex(*answer.x),integrate(complex(*answer.x))


def test_spatial_refinement_converges_to_continuous_ode_poles_without_root_or_phase_fitting():
    exact=np.array([ode_pole(index)[0] for index in range(1,7)])
    errors=[]
    for intervals in (64,128,256):
        z=np.linspace(0.,100.,intervals+1);v=.2+1j*(.001+.003*z/100)
        values,_,_,_=closed_depth_modes(z,v,[0],[intervals],[1.],12)
        errors.append(np.max(abs(values[:6]-exact)))
    assert errors[0]>errors[1]*3 and errors[1]>errors[2]*3 and errors[-1]<2e-5


def test_strong_gradient_and_oversized_steps_do_not_return_duplicate_or_zero_modes():
    z=np.linspace(0.,100.,129);v=.2+1j*np.linspace(.001,.012,len(z))
    with pytest.raises(RuntimeError,match="failed to converge"):closed_depth_modes(z,v,[0],[128],[1.],24)
    with pytest.raises(RuntimeError,match="step is too large"):closed_depth_modes(z,v,[0],[128],[1.],24,complex_detour=.25)
    values,phi,_,info=closed_depth_modes(z,v,[0],[128],[1.],24,complex_steps=16,complex_detour=.25)
    assert np.isfinite(values).all() and np.isfinite(phi).all() and info["complex_continuation"]["closed_complex_detour"]==.25


def test_native_physical_loss_gradient_is_supported_and_observable_in_receipts():
    c=closed_config(points=256,count=32);c.environment.ssp.data[-1].attenuation=1.2
    s=ForwardScenario.from_simulation_config(c);request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES})
    r=create_forward_model("kraken",solver=c.solver).run(s,request)
    assert verify_result_receipt(r) and np.isfinite(r.pressure).all()
    for mesh in r.modes.profiles[0][0].metadata["closed_spectrum"]["mesh_diagnostics"]:
        assert mesh["complex_continuation"] is not None
    c.solver.closed_complex_steps=16
    other=create_forward_model("kraken",solver=c.solver).run(s,request)
    assert other.provenance["execution_receipt"]["controls_sha256"]!=r.provenance["execution_receipt"]["controls_sha256"]
    np.testing.assert_allclose(other.pressure,r.pressure,rtol=1e-7,atol=1e-10)


@pytest.mark.parametrize("key,value",[("closed_complex_steps",0),("closed_complex_max_iterations",True),
    ("closed_eigen_tolerance",0.),("closed_eigen_tolerance",np.nan),("closed_complex_detour",2.)])
def test_bad_continuation_controls_fail_before_mesh_allocation(key,value,monkeypatch):
    c=closed_config();setattr(c.solver,key,value)
    def unexpected(*args,**kwargs):pytest.fail("mesh allocated before invalid numerical control rejection")
    engine=PyKraken(c);monkeypatch.setattr(engine,"_mesh",unexpected)
    with pytest.raises((ValueError,TypeError)):engine.run_normal_modes(include_field=False)


def test_complex_controls_cannot_be_silently_discarded_by_open_or_at_paths():
    c=closed_config();c.solver.closed_depth_modes=0;c.solver.closed_complex_steps=16
    with pytest.raises(NotImplementedError):PyKraken(c).run_normal_modes(include_field=False)
    with pytest.raises(ForwardCapabilityError):create_forward_model("kraken",provider="at",solver=c.solver)
