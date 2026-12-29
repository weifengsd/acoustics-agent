"""Typed 3D rays: physical paths, source identity, budgets and failed reruns."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest

from pyacoustics.forward import ForwardOutput,ForwardRequest,ForwardScenario,ForwardCapabilityError,RunGrid
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.forward_rays import RayGrid,RayOutputControls,RayPath
from pyacoustics.models import create_forward_model
from pyacoustics.schema import SourceModel,Bathymetry3DModel
from pyacoustics.simulation import Simulation
from tests.unit.test_forward3d import small_config

RAYS=ForwardRequest(frozenset({ForwardOutput.RAYS}))


def single_config():
    c=small_config();c.geometry.receivers.bearings_deg=None
    c.solver.num_elevation_beams=c.solver.num_azimuth_beams=1
    c.solver.elevation_angles=c.solver.azimuth_angles=(0.,0.)
    c.solver.box_x=220.;c.solver.box_y=200.;c.solver.box_z=300.
    return c


def assert_paths_equal(a,b):
    for name in RayPath.__dataclass_fields__:
        va,vb=getattr(a,name),getattr(b,name)
        if isinstance(va,np.ndarray):np.testing.assert_array_equal(va,vb)
        else:assert va==vb


def test_single_ray_without_bearing_has_explicit_time_q_and_domain():
    c=single_config();model=NativeBellhop3DForwardModel(c.solver)
    assert model.capabilities==frozenset({ForwardOutput.RAYS})
    scene=ForwardScenario.from_simulation_config(c)
    receiver=deepcopy(scene.receivers);receiver.bearings_deg=None
    scene=replace(scene,receivers=receiver,run_grid=RunGrid(scene.run_grid.ranges_m,scene.run_grid.depths_m))
    result=model.run(scene,RAYS)
    assert result.pressure is None and result.arrivals is None and result.bearings_deg is None
    fan=result.rays.fans[0,0,0,0];path=fan.paths[0,0]
    assert fan.paths.shape==(1,1)
    np.testing.assert_array_equal(path.position_m[-1],[220.,0.,100.])
    np.testing.assert_allclose(path.travel_time_s,path.position_m[:,0]/1500.,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(path.dynamic_q[:,0,0],path.position_m[:,0],rtol=1e-12)
    np.testing.assert_array_equal(path.path_amplitude,np.ones(path.point_count,complex))
    assert result.rays.ray_count==1 and path.termination=="finite-domain"
    with pytest.raises(ForwardCapabilityError):model.run(ForwardScenario.from_simulation_config(c),ForwardRequest.coherent_field())


def test_factory_retains_every_frequency_xyz_and_launch_identity():
    c=small_config();c.solver.num_elevation_beams=c.solver.num_azimuth_beams=3
    c.geometry.source.x=np.array([-5.,5.]);c.geometry.source.y=[0.,10.];c.geometry.source.depths=[80.,100.]
    scene=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(200.,300.))
    model=create_forward_model("bellhop3d",elevation_angles=(-10.,10.),azimuth_angles=(-30.,30.),
        num_elevation_beams=3,num_azimuth_beams=3,step_size=5.)
    result=model.run(scene,RAYS)
    assert result.rays.fans.shape==(2,2,2,2) and result.rays.ray_count==144
    for f,frequency in enumerate(scene.frequency_grid_hz):
        for ix,x in enumerate(scene.source.x):
            for iy,y in enumerate(scene.source.y):
                for iz,z in enumerate(scene.source.depths):
                    one=replace(scene,frequency_hz=frequency,frequencies_hz=None,source=SourceModel([z],x=[x],y=[y]))
                    independent=model.run(one,RAYS).rays.fans[0,0,0,0]
                    for launch in np.ndindex(3,3):assert_paths_equal(result.rays.fans[f,ix,iy,iz].paths[launch],independent.paths[launch])
    assert result.provenance["ray_output_controls"]["max_rays"]==1000000


@pytest.mark.parametrize("mode",["coherent","incoherent","semicoherent"])
def test_mixed_outputs_do_not_reinterpret_or_weight_the_ray_paths(mode):
    c=small_config();c.solver.num_elevation_beams=c.solver.num_azimuth_beams=3
    scene=ForwardScenario.from_simulation_config(c);model=NativeBellhop3DForwardModel(c.solver,mode_addition=mode)
    field=ForwardOutput.PRESSURE if mode=="coherent" else ForwardOutput.INTENSITY
    combined=model.run(scene,ForwardRequest(frozenset({field,ForwardOutput.ARRIVALS,ForwardOutput.RAYS})))
    paths=model.run(scene,RAYS)
    for launch in np.ndindex(3,3):assert_paths_equal(combined.rays.fans[0,0,0,0].paths[launch],paths.rays.fans[0,0,0,0].paths[launch])
    separate=model.run(scene,ForwardRequest(frozenset({field})))
    np.testing.assert_array_equal(getattr(combined,field.value),getattr(separate,field.value))


@pytest.mark.parametrize("kwargs",[{"max_rays":0},{"max_path_points":True},{"max_path_points":1.5},
                                   {"max_output_mib":np.inf},{"max_output_mib":False}])
def test_invalid_output_controls(kwargs):
    with pytest.raises(ValueError):RayOutputControls(**kwargs)


@pytest.mark.parametrize("kwargs",[{"max_rays":1},{"max_path_points":1},{"max_output_mib":1e-8}])
def test_output_admission_precedes_any_requested_numerics(kwargs,monkeypatch):
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    def forbidden(*a,**k):pytest.fail("Numerics started before ray admission")
    monkeypatch.setattr(PyBellhop3D,"run_ray_tracing",forbidden)
    c=small_config();model=NativeBellhop3DForwardModel(c.solver,ray_output_controls=RayOutputControls(**kwargs))
    with pytest.raises(MemoryError):model.run(ForwardScenario.from_simulation_config(c),ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.RAYS}))


def test_actual_point_budget_rejects_fan_and_model_recovers():
    c=small_config();scene=ForwardScenario.from_simulation_config(c)
    constrained=NativeBellhop3DForwardModel(c.solver,ray_output_controls=RayOutputControls(max_path_points=30))
    with pytest.raises(MemoryError,match="budget"):constrained.run(scene,RAYS)
    model=NativeBellhop3DForwardModel(c.solver);before=model.run(scene,RAYS)
    scene.environment.bottom.bathymetry_3d=Bathymetry3DModel([1000.,2000.],[1000.,2000.],[[200.,200.],[200.,200.]])
    with pytest.raises(ValueError,match="intersection"):model.run(scene,RAYS)
    scene.environment.bottom.bathymetry_3d=None;after=model.run(scene,RAYS)
    assert_paths_equal(before.rays.fans[0,0,0,0].paths[0,0],after.rays.fans[0,0,0,0].paths[0,0])


def test_duplicate_source_positions_and_frequencies_remain_distinct_entries():
    c=single_config();c.geometry.source.x=[0.,0.];c.geometry.source.depths=[100.,100.]
    scene=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(200.,200.))
    result=NativeBellhop3DForwardModel(c.solver).run(scene,RAYS)
    assert result.rays.fans.shape==(2,2,1,2) and result.rays.ray_count==8
    assert result.rays.fans[0,0,0,0] is not result.rays.fans[1,1,0,1]


@pytest.mark.parametrize("kind",["nan-time","real-time","bad-source","bad-launch","negative-bounces"])
def test_revalidation_rejects_mutated_diagnostic_data(kind):
    c=single_config();r=NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),RAYS)
    fan=r.rays.fans[0,0,0,0];path=fan.paths[0,0]
    if kind=="nan-time":path.travel_time_s[-1]=np.nan+1j
    elif kind=="real-time":fan.paths[0,0]=replace(path,travel_time_s=path.travel_time_s.real.copy())
    elif kind=="bad-source":r.rays.coordinates["source_x"][0]+=1.
    elif kind=="bad-launch":fan.paths[0,0]=replace(path,launch_elevation_deg=1.)
    else:path.top_bounces[-1]=-1
    with pytest.raises((ValueError,TypeError)):r.validate(RAYS)


def test_late_frequency_failure_does_not_publish_or_poison_partial_rays(monkeypatch):
    import pyacoustics.forward_rays as adapter
    real=adapter.native_ray_fan
    c=single_config();scene=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(200.,300.))
    model=NativeBellhop3DForwardModel(c.solver)
    def fail(config,*args):
        if config.frequency==300.:raise RuntimeError("late frequency")
        return real(config,*args)
    monkeypatch.setattr(adapter,"native_ray_fan",fail)
    with pytest.raises(RuntimeError,match="late frequency"):model.run(scene,RAYS)
    recovered=model.run(replace(scene,frequencies_hz=None),RAYS)
    assert recovered.rays.fans.shape==(1,1,1,1)


def test_raw_source_metadata_and_simulation_paths_clear_after_failed_rerun():
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    c=single_config();c.environment.bottom.bathymetry_3d=Bathymetry3DModel([-200.,200.],[-200.,200.],[[200.,200.],[200.,200.]])
    solver=PyBellhop3D(c);solver.run_ray_tracing();assert solver.ray_source_groups
    c.geometry.source.x=[0.,1000.]
    with pytest.raises(ValueError):solver.run_ray_tracing()
    assert solver.ray_source_groups==[]
    c.geometry.source.x=[0.];simulation=Simulation(c);simulation.run();assert simulation.ray_paths_3d
    simulation.config.geometry.source.x=[1000.]
    with pytest.raises(ValueError):simulation.run()
    assert simulation.ray_paths_3d is None and simulation._ray_source_groups_3d==[]


def test_planar_contact_reflects_at_exact_event_without_minimum_step_overshoot():
    c=single_config();c.geometry.source.depths=[80.]
    c.solver.elevation_angles=(-35.,-35.);c.solver.azimuth_angles=(-20.,-20.);c.solver.step_size=2.
    c.solver.box_x=c.solver.box_y=250.
    result=NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),RAYS)
    path=result.rays.fans[0,0,0,0].paths[0,0]
    hit=np.flatnonzero(path.top_bounces>0)[0]
    length=80./np.sin(np.radians(35.))
    expected=np.array([np.cos(np.radians(35.))*np.cos(np.radians(20.)),
        -np.cos(np.radians(35.))*np.sin(np.radians(20.)),-np.sin(np.radians(35.))])*length+[0.,0.,80.]
    np.testing.assert_allclose(path.position_m[hit],expected,rtol=0.,atol=1e-11)
    assert np.min(path.position_m[:,2])>=0. and path.position_m[hit,2]==0.
    np.testing.assert_allclose(path.travel_time_s[hit],length/1500.,rtol=1e-12)
    np.testing.assert_array_equal(path.path_amplitude[hit:],-np.ones(path.point_count-hit,complex))
