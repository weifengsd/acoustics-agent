"""3D canonical axes, global coordinates and legacy compatibility gates."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import ForwardCapabilityError, ForwardRequest, ForwardScenario, NativeBellhopForwardModel, RunGrid
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.models import create_forward_model
from pyacoustics.schema import (Bellhop3DConfig, BellhopConfig, BoundaryCondition, EnvironmentModel,
    GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPLayer, SSPModel, Bathymetry3DModel)
from pyacoustics.simulation import Simulation


def small_config():
    return SimulationConfig("canonical-3d", 200.,
        EnvironmentModel(SSPModel([SSPLayer(0.,1500.),SSPLayer(200.,1500.)]),BoundaryCondition("rigid",depth=200.)),
        GeometryModel(SourceModel([100.]),ReceiverModel([100.,200.],[50.,100.],bearings_deg=[-10.,10.])),
        Bellhop3DConfig((-10.,10.),(-30.,30.),num_elevation_beams=5,num_azimuth_beams=5,step_size=5.))


def test_legacy_bearing_mapping_does_not_mutate_config():
    config = small_config()
    config.geometry.receivers.bearings_deg = None
    config.solver.receiver_bearings = [-10.,10.]
    scenario = ForwardScenario.from_simulation_config(config)
    assert scenario.run_grid.bearings_deg == (-10.,10.)
    assert scenario.receivers.bearings_deg == [-10.,10.]
    assert config.geometry.receivers.bearings_deg is None
    config.geometry.receivers.bearings_deg = [0.]
    with pytest.raises(ValueError, match="disagree"):
        ForwardScenario.from_simulation_config(config)


def test_canonical_3d_matches_unsqueezed_simulation():
    config = small_config()
    scenario = ForwardScenario.from_simulation_config(config)
    result = NativeBellhop3DForwardModel(config.solver).run(scenario,ForwardRequest.coherent_field())
    simulation = Simulation(config)
    simulation.compute_coherent_tl_3d_receiver_grid(theta_grid_deg=np.asarray([-10.,10.]),
        r_grid=np.asarray([100.,200.]),z_grid=np.asarray([50.,100.]))
    raw = simulation._coherent_pressure_receiver_grid_3d_full[0]
    np.testing.assert_array_equal(result.pressure,raw.transpose(0,1,3,2,4,5)[None,...])
    assert result.pressure.shape == (1,1,1,1,2,2,2)
    assert result.field_axes == ("frequency","source_x","source_y","source_depth","bearing","receiver_depth","range")
    assert np.linalg.norm(result.pressure)>0
    np.testing.assert_array_equal(result.transfer_function,result.pressure)
    np.testing.assert_allclose(result.transmission_loss_db,-20*np.log10(np.maximum(abs(result.pressure),1e-15)))


def test_frequency_xy_depth_axes_match_independent_sources():
    config = small_config()
    config.geometry.source.x = [-5.,5.]
    config.geometry.source.y = [0.,10.]
    config.geometry.source.depths = [50.,100.]
    scenario = replace(ForwardScenario.from_simulation_config(config),frequencies_hz=(200.,300.))
    model = NativeBellhop3DForwardModel(config.solver)
    result = model.run(scenario,ForwardRequest.coherent_field())
    assert result.pressure.shape == (2,2,2,2,2,2,2)
    for f,frequency in enumerate(scenario.frequency_grid_hz):
        for ix,x in enumerate(config.geometry.source.x):
            for iy,y in enumerate(config.geometry.source.y):
                for iz,z in enumerate(config.geometry.source.depths):
                    one = replace(scenario,frequency_hz=frequency,frequencies_hz=None,
                                  source=SourceModel([z],x=[x],y=[y]))
                    separate = model.run(one,ForwardRequest.coherent_field())
                    np.testing.assert_allclose(result.pressure[f,ix,iy,iz],separate.pressure[0,0,0,0],rtol=1e-12,atol=1e-15)


def test_homogeneous_translation_and_receiver_axis_permutation():
    config = small_config()
    scene = ForwardScenario.from_simulation_config(config)
    model = NativeBellhop3DForwardModel(config.solver)
    original = model.run(scene,ForwardRequest.coherent_field()).pressure
    translated = replace(scene,source=SourceModel([100.],x=[10.],y=[20.]))
    moved = model.run(translated,ForwardRequest.coherent_field()).pressure
    np.testing.assert_allclose(original,moved,rtol=1e-11,atol=1e-15)
    receiver = ReceiverModel([200.,100.],[100.,50.],bearings_deg=[10.,-10.])
    permuted = replace(scene,receivers=receiver,run_grid=RunGrid((200.,100.),(100.,50.),(10.,-10.)))
    result = model.run(permuted,ForwardRequest.coherent_field()).pressure
    np.testing.assert_array_equal(result,original[...,::-1,::-1,::-1])


def test_hexahedral_environment_and_global_translation():
    config = small_config()
    config.environment.ssp = SSPModel(data=[],type="hexahedral-3d",x=[-500.,500.],y=[-500.,500.],z=[0.,200.],
                                     c=np.full((2,2,2),1500.).tolist())
    scenario = ForwardScenario.from_simulation_config(config)
    model = NativeBellhop3DForwardModel(config.solver)
    base = model.run(scenario,ForwardRequest.coherent_field()).pressure
    moved_environment = deepcopy(config.environment)
    moved_environment.ssp.x = [-490.,510.]
    moved_environment.ssp.y = [-480.,520.]
    moved = replace(scenario,source=SourceModel([100.],x=[10.],y=[20.]),environment=moved_environment)
    np.testing.assert_allclose(model.run(moved,ForwardRequest.coherent_field()).pressure,base,rtol=1e-10,atol=1e-15)


def test_factory_supports_3d_without_common_2d_compiler():
    config = small_config()
    model = create_forward_model("bellhop3d",elevation_angles=(-10.,10.),azimuth_angles=(-30.,30.),
        num_elevation_beams=5,num_azimuth_beams=5,step_size=5.)
    result = model.run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    assert result.pressure.ndim == 7


def test_bearing_mismatch_and_2d_consumption_are_rejected():
    config = small_config()
    scene = ForwardScenario.from_simulation_config(config)
    scene.receivers.bearings_deg = [0.]
    with pytest.raises(ValueError, match="identical"):
        scene.validate_coordinates()
    scene = ForwardScenario.from_simulation_config(config)
    scene = replace(scene,receivers=ReceiverModel([100.,200.],[50.,100.],bearings_deg=[0.]),
                    run_grid=RunGrid((100.,200.),(50.,100.),(0.,)))
    with pytest.raises(ForwardCapabilityError, match="bearings"):
        NativeBellhopForwardModel(BellhopConfig((-10.,10.),num_beams=5,step_size=5.)).run(scene,ForwardRequest.coherent_field())
    with pytest.raises(ForwardCapabilityError, match="bearings"):
        create_forward_model("bellhop").run(scene,ForwardRequest.coherent_field())


@pytest.mark.parametrize("axis", [[np.nan],[],[[0.]], [np.inf]])
def test_invalid_bearings(axis):
    with pytest.raises(ValueError, match="bearings"):
        RunGrid((100.,),(100.,),axis)


def test_output_budget_rejects_before_solver(monkeypatch):
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    config = small_config()
    config.solver.max_output_mib = .00001
    def forbidden(*args,**kwargs):
        pytest.fail("3D solver started before output admission")
    monkeypatch.setattr(PyBellhop3D,"run_beam_tracing",forbidden)
    with pytest.raises(MemoryError, match="max_output_mib"):
        NativeBellhop3DForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())


def test_failed_3d_recompute_clears_full_and_squeezed_caches():
    simulation = Simulation(small_config())
    simulation.compute_coherent_tl_3d_receiver_grid()
    with pytest.raises(ValueError, match="theta_grid"):
        simulation.compute_coherent_tl_3d_receiver_grid(theta_grid_deg=[])
    assert simulation._coherent_pressure_receiver_grid_3d is None
    assert simulation._coherent_pressure_receiver_grid_3d_full is None


def test_terrain_is_consumed_and_translates_with_global_scene():
    config = small_config()
    config.solver.elevation_angles = (-45.,45.)
    config.geometry.source.depths = [150.]
    baseline = NativeBellhop3DForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    config.environment.bottom.bathymetry_3d = Bathymetry3DModel(x=[-500.,500.],y=[-500.,500.],
        z=[[185.,195.],[205.,215.]])
    scene = ForwardScenario.from_simulation_config(config)
    model = NativeBellhop3DForwardModel(config.solver)
    terrain = model.run(scene,ForwardRequest.coherent_field()).pressure
    assert np.linalg.norm(terrain-baseline.pressure)>1e-8
    environment = deepcopy(scene.environment)
    environment.bottom.bathymetry_3d.x = [-490.,510.]
    environment.bottom.bathymetry_3d.y = [-480.,520.]
    shifted = replace(scene,environment=environment,source=SourceModel([150.],x=[10.],y=[20.]))
    np.testing.assert_allclose(model.run(shifted,ForwardRequest.coherent_field()).pressure,terrain,rtol=1e-9,atol=1e-14)


@pytest.mark.parametrize("key", ["reflection_table","bathymetry","bathymetry_geoacoustics"])
def test_unused_boundary_format_parameters_are_rejected_before_trace(monkeypatch,key):
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    config = small_config()
    setattr(config.environment.bottom,key,[(0.,0.)])
    def forbidden(*args,**kwargs):
        pytest.fail("Ignored boundary field reached numerical trace")
    monkeypatch.setattr(PyBellhop3D,"run_beam_tracing",forbidden)
    with pytest.raises(ForwardCapabilityError,match=key):
        NativeBellhop3DForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())


def test_3d_export_consumes_canonical_bearings_and_rejects_conflict(tmp_path):
    from pyacoustics.solvers.external_io import generate_at_bellhop3d_env
    config = small_config()
    generate_at_bellhop3d_env(config,tmp_path/"case.env")
    config.solver.receiver_bearings = [0.]
    with pytest.raises(ValueError,match="bearings"):
        generate_at_bellhop3d_env(config,tmp_path/"bad.env")


def test_repeated_ranges_remain_repeated_output_positions():
    config = small_config()
    config.geometry.receivers.ranges = [200.,100.,200.]
    result = NativeBellhop3DForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    assert result.pressure.shape[-1]==3
    np.testing.assert_array_equal(result.pressure[...,0],result.pressure[...,2])


def test_numpy_source_coordinates_and_controls_have_serializable_provenance():
    import json
    config = small_config()
    config.geometry.source.x = np.asarray([0.,10.])
    config.geometry.source.y = np.asarray([0.])
    config.solver.num_elevation_beams = np.int64(5)
    config.solver.num_azimuth_beams = np.int64(5)
    result = NativeBellhop3DForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    json.dumps(result.provenance)
    assert result.pressure.shape[1:3] == (2,1)
