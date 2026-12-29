"""Closed depth-mode ranks, weighted residues and complete-prefix near fields."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import ForwardScenario,ForwardRequest,ForwardOutput,ForwardCapabilityError
from pyacoustics.models import create_forward_model
from pyacoustics.schema import (SimulationConfig,EnvironmentModel,SSPModel,SSPLayer,BoundaryCondition,
    GeometryModel,SourceModel,ReceiverModel,KrakenConfig)
from pyacoustics.solvers.kraken import PyKraken
from pyacoustics.solvers.kraken.closed_spectrum import closed_depth_modes
from pyacoustics.solvers.kraken.material import KrakenWaterProfile
from pyacoustics.solvers.kraken.field import compute_field
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_kraken_hankel import image_pressure
from tests.unit.test_forward_at import scene,at_bin


def closed_config(points=512,count=64,loss=.65):
    return SimulationConfig("closed native",100.,EnvironmentModel(
        SSPModel([SSPLayer(0.,1500.,attenuation=loss),SSPLayer(100.,1500.,attenuation=loss)]),BoundaryCondition("vacuum",depth=100.)),
        GeometryModel(SourceModel([37.]),ReceiverModel([1.,2.,10.,50.,200.],[18.,37.,63.])),
        KrakenConfig(n_mesh_points=points,mesh_multiplier=[1,2],closed_depth_modes=count,radial_transform="hankel"))


@pytest.mark.parametrize("top,bottom",[(False,False),(False,True),(True,False),(True,True)])
def test_all_closed_endpoint_pairs_have_exact_discrete_rank_and_weighted_orthogonality(top,bottom):
    intervals=128;z=np.linspace(0.,100.,intervals+1);wave=.42+.005j
    roots,phi,mass,diagnostic=closed_depth_modes(z,np.full(z.shape,wave*wave),[0],[intervals],[1.],32,
        top_rigid=top,bottom_rigid=bottom)
    index=np.arange(32)+(0 if top and bottom else 1 if not top and not bottom else .5)
    expected=wave*wave-4/(100/intervals)**2*np.sin(index*np.pi/(2*intervals))**2
    np.testing.assert_allclose(roots,expected,rtol=0,atol=2e-12)
    np.testing.assert_allclose((phi*mass)@phi.T,np.eye(32),rtol=0,atol=2e-12)
    assert np.any(roots.real<0) and np.any(roots.real>0)
    if not top:np.testing.assert_array_equal(phi[:,0],0.)
    if not bottom:np.testing.assert_array_equal(phi[:,-1],0.)


def test_symmetric_density_interface_keeps_analytic_roots_and_pressure_residues():
    intervals=128;z=np.linspace(0.,100.,intervals+1);wave=.42
    roots,phi,mass,_=closed_depth_modes(z,np.full(z.shape,wave*wave),[0,64],[64,128],[1.,2.],24)
    n=np.arange(1,25)
    expected=wave*wave-4/(100/intervals)**2*np.sin(n*np.pi/(2*intervals))**2
    np.testing.assert_allclose(roots,expected,rtol=0,atol=2e-12)
    analytic=np.sin(n[:,None]*np.pi*z[None,:]/100)
    for i,index in enumerate(n):
        if index%2==1:analytic[i]*=2/np.sqrt(100*(1+1/2))
        else:
            analytic[i]*=2/np.sqrt(100*(1+2))
            analytic[i,z>50]*=2
    # Products fix physical residues without fitting an arbitrary eigenvector sign.
    np.testing.assert_allclose(phi[:,:,None]*phi[:,None,:],analytic[:,:,None]*analytic[:,None,:],rtol=0,atol=3e-13)
    np.testing.assert_allclose((phi*mass)@phi.T,np.eye(24),rtol=0,atol=2e-12)


def test_native_controller_tracks_depth_rank_and_converges_to_independent_images():
    c=closed_config(count=256);s=ForwardScenario.from_simulation_config(c)
    water=KrakenWaterProfile(c.environment,c.frequency)
    reference=image_pressure(2*np.pi*c.frequency/water.sample(37.),np.array(s.run_grid.ranges_m),np.array(s.run_grid.depths_m))
    errors=[]
    for points in (512,1024,2048):
        c.solver.n_mesh_points=points
        r=create_forward_model("kraken",solver=c.solver).run(s,ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES}))
        profile=r.modes.profiles[0][0]
        assert profile.mode_count==256 and np.count_nonzero((profile.wavenumbers_1pm**2).real<0)>200
        assert profile.metadata["closed_spectrum"]["rank_tracking"]=="independent eigenvalue rank on every mesh"
        errors.append(np.linalg.norm(r.pressure[0,0]-reference)/np.linalg.norm(reference))
        assert verify_result_receipt(r)
    assert errors[0]>errors[1]>errors[2] and errors[-1]<1e-3


def test_explicit_native_provider_preserves_all_axes_duplicates_modes_and_incoherent_observable():
    from pyacoustics.forward import RunGrid
    c=closed_config();s=ForwardScenario.from_simulation_config(c)
    s=replace(s,frequency_hz=120.,frequencies_hz=(120.,80.,120.),source=SourceModel([37.,63.]),
        receivers=ReceiverModel([10.,1.,10.],[63.,18.,63.]),run_grid=RunGrid((10.,1.,10.),(63.,18.,63.)))
    c.solver.frequencies_hz=list(s.frequency_grid_hz)
    model=create_forward_model("kraken",solver=c.solver)
    request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES,ForwardOutput.INTENSITY})
    r=model.run(s,request)
    assert r.pressure.shape==(3,2,3,3)
    np.testing.assert_array_equal(r.pressure[0],r.pressure[2]);np.testing.assert_array_equal(r.pressure[:,:,:,0],r.pressure[:,:,:,2])
    np.testing.assert_allclose(r.intensity,abs(r.pressure)**2,rtol=0,atol=0)
    np.testing.assert_array_equal(r.modes.frequencies_hz,s.frequency_grid_hz)
    assert all(not item["internal_field_computed"] for item in r.diagnostics["runs"])
    c.solver.field_option="RA I";model=create_forward_model("kraken",solver=c.solver)
    with pytest.raises(ForwardCapabilityError):model.run(s,ForwardRequest.coherent_field())
    r=model.run(s,ForwardRequest(frozenset({ForwardOutput.INTENSITY,ForwardOutput.TL})))
    assert r.pressure is None and r.intensity.shape==(3,2,3,3)
    np.testing.assert_allclose(r.transmission_loss_db,-10*np.log10(np.maximum(r.intensity,1e-30)))


def test_explicit_open_provider_matches_existing_common_native_values():
    from pyacoustics.models import compile_kraken_scenario,KrakenControls
    s=scene();config=compile_kraken_scenario(s,KrakenControls(.5,100))
    a=create_forward_model("kraken",depth_step_m=.5,max_modes=100).run(s,ForwardRequest.coherent_field())
    b=create_forward_model("kraken",solver=config.solver).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(a.pressure,b.pressure)
    np.testing.assert_array_equal(a.transmission_loss_db,b.transmission_loss_db)


@pytest.mark.parametrize("change",["halfspace","pattern","phase_band","mode_capacity","mesh","inactive_material","roughness","bathy_metadata"])
def test_closed_unsupported_or_unresolved_inputs_are_rejected_before_eigenvectors(change,monkeypatch):
    from pyacoustics.solvers.kraken import closed_spectrum
    c=closed_config()
    if change=="halfspace":c.environment.bottom=BoundaryCondition("acousto-elastic",depth=100.,c_p=1800.,density=1.8)
    elif change=="pattern":c.geometry.source.beam_pattern=[(-90.,0.),(90.,0.)]
    elif change=="phase_band":c.solver.phase_speed_limits=(1500.,1800.)
    elif change=="mode_capacity":c.solver.closed_depth_modes=1024
    elif change=="mesh":c.solver.mesh_multiplier=[1,1]
    elif change=="inactive_material":c.environment.bottom.c_p=1800.
    elif change=="roughness":c.environment.bottom.rms_roughness_m=1.
    elif change=="bathy_metadata":c.environment.bottom.bathymetry_interpolation="linear"
    def unexpected(*args,**kwargs):pytest.fail("eigenvectors computed before rejection")
    monkeypatch.setattr(closed_spectrum,"eigh_tridiagonal",unexpected)
    with pytest.raises((ValueError,NotImplementedError,ForwardCapabilityError)):
        create_forward_model("kraken",solver=c.solver).run(ForwardScenario.from_simulation_config(c),ForwardRequest.coherent_field())


def test_at_and_output_budget_do_not_silently_drop_closed_spectrum_controls(monkeypatch):
    from pyacoustics.forward_modes import ModeOutputControls
    from pyacoustics.solvers.external import KrakenExternal
    from pyacoustics.solvers.kraken.tl_parity import run_at_tl_grid
    c=closed_config();c.solver.radial_transform="asymptotic"
    with pytest.raises(ForwardCapabilityError,match="closed_depth_modes"):create_forward_model("kraken",provider="at",solver=c.solver)
    with pytest.raises(ValueError,match="closed_depth_modes"):KrakenExternal(c).run()
    with pytest.raises(ValueError,match="closed_depth_modes"):run_at_tl_grid(c,np.array([1.]),np.array([37.]))
    def unexpected(*args,**kwargs):pytest.fail("solver ran before output rejection")
    monkeypatch.setattr(PyKraken,"run_normal_modes",unexpected)
    model=create_forward_model("kraken",solver=c.solver,mode_output_controls=ModeOutputControls(1e-7))
    with pytest.raises(ForwardCapabilityError,match="modal arrays"):
        model.run(ForwardScenario.from_simulation_config(c),ForwardRequest(frozenset({ForwardOutput.MODES})))
    model=create_forward_model("kraken",solver=c.solver,max_output_mib=1e-7)
    with pytest.raises(ForwardCapabilityError,match="tensor estimate"):
        model.run(ForwardScenario.from_simulation_config(c),ForwardRequest.coherent_field())


def test_shared_scene_validation_rejects_inactive_fluid_shear_loss():
    s=scene();s.environment.bottom.attenuation_s=1.
    from pyacoustics.models import compile_kraken_scenario,KrakenControls
    solver=compile_kraken_scenario(s,KrakenControls(.5,100)).solver
    for provider in ("native","at"):
        selected=deepcopy(solver)
        if provider=="at":selected.mesh_multiplier=[1,2,4,8,16]
        with pytest.raises(ForwardCapabilityError,match="shear attenuation"):
            create_forward_model("kraken",provider=provider,solver=selected).run(s,ForwardRequest.coherent_field())


def test_direct_intensity_has_no_tl_floor_and_empty_modes_have_zero_response():
    args=(np.zeros((1,2)),np.array([.04]),np.array([0.,1.]),np.array([1.,2.]),.5,np.array([.5]))
    value=compute_field(*args,field_option="RA I",return_intensity=True)
    np.testing.assert_array_equal(value,0.)
    args=(np.zeros((0,2)),np.array([]),*args[2:])
    np.testing.assert_array_equal(compute_field(*args,return_intensity=True),0.)
    with pytest.raises(ValueError):compute_field(*args,return_pressure=True,return_intensity=True)


def test_uniform_lossless_cutoff_cannot_be_published_as_a_finite_mesh_regularization():
    c=closed_config(loss=0.);c.frequency=1500/(2*100)
    raw=PyKraken(c).run_normal_modes(include_field=False)
    assert raw["closed_spectrum"]["analytic_cutoff_mode_indices"]==[0]
    with pytest.raises(ValueError,match="cutoff pole"):PyKraken(c).run_normal_modes()
    s=ForwardScenario.from_simulation_config(c);model=create_forward_model("kraken",solver=c.solver)
    with pytest.raises(ValueError,match="cutoff pole"):model.run(s,ForwardRequest.coherent_field())
    r=model.run(s,ForwardRequest(frozenset({ForwardOutput.MODES})))
    assert r.modes.profiles[0][0].metadata["closed_spectrum"]["analytic_cutoff_mode_indices"]==[0]


def test_actual_at_inverse_iteration_failure_rejects_canonical_results_before_field(monkeypatch):
    from pyacoustics.solvers.external import ExternalSolver
    c=closed_config(2048,6);c.frequency=50.
    c.solver.closed_depth_modes=0;c.solver.radial_transform="asymptotic"
    c.solver.phase_speed_limits=(1500.,1e6);c.solver.mesh_multiplier=[1,2,4,8,16]
    calls=[];original=ExternalSolver.run_command
    def capture(self,args,**kwargs):
        calls.append(args[0]);return original(self,args,**kwargs)
    monkeypatch.setattr(ExternalSolver,"run_command",capture)
    model=create_forward_model("kraken",provider="at",solver=c.solver,at_bin_path=at_bin())
    with pytest.raises(RuntimeError,match="inverse iteration failed"):
        model.run(ForwardScenario.from_simulation_config(c),ForwardRequest.coherent_field())
    assert len(calls)==1 and "krakenc" in calls[0] and not any("field" in name for name in calls)
