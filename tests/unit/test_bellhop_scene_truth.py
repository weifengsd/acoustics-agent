"""Native source precision, SSP consumption and per-source automatic ray fans."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import (ForwardCapabilityError, ForwardOutput, ForwardRequest,
    ForwardScenario, NativeBellhopForwardModel)
from pyacoustics.schema import (BellhopConfig, BoundaryCondition, EnvironmentModel,
    GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPModel, SSPLayer)
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.core import PyBellhop


def config():
    return SimulationConfig("native-scene-truth", 200.,
        EnvironmentModel(SSPModel([SSPLayer(0.,1500.), SSPLayer(500.,1500.)], type="c-linear"),
            BoundaryCondition("rigid", depth=500.)),
        GeometryModel(SourceModel([100.123456789, 120.987654321]), ReceiverModel([100.,200.], [75.,125.])),
        BellhopConfig((-20.,20.), num_beams=21, step_size=.5, beam_type="cerveny_cartesian"))


def request(mode):
    return ForwardRequest.coherent_field() if mode == "coherent" else ForwardRequest(frozenset({ForwardOutput.INTENSITY,ForwardOutput.TL}))


@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
def test_native_computation_uses_exact_requested_source_depths(mode, monkeypatch):
    c = config()
    seen = []
    original = PyBellhop.run_beam_tracing
    def trace(solver, *args, **kwargs):
        seen.append(float(kwargs.get("source_depth", solver.config.geometry.source.depths[0])))
        return original(solver, *args, **kwargs)
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", trace)
    result = NativeBellhopForwardModel(c.solver, mode_addition=mode).run(ForwardScenario.from_simulation_config(c), request(mode))
    assert seen == c.geometry.source.depths
    np.testing.assert_array_equal(result.source_depths_m, c.geometry.source.depths)


@pytest.mark.parametrize("field", ["ranges", "c_matrix", "x", "y", "z", "c"])
@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
def test_unused_spatial_ssp_fields_fail_before_simulation(field, mode, monkeypatch):
    c = config()
    setattr(c.environment.ssp, field, [1.])
    monkeypatch.setattr(Simulation, "__init__", lambda *a, **k: pytest.fail("ignored SSP reached solver"))
    with pytest.raises(ForwardCapabilityError, match=field):
        NativeBellhopForwardModel(c.solver, mode_addition=mode).run(ForwardScenario.from_simulation_config(c), request(mode))


def test_analytic_table_is_not_silently_replaced_by_fixed_munk(monkeypatch):
    c = config()
    c.environment.ssp.type = "analytic"
    monkeypatch.setattr(Simulation, "__init__", lambda *a, **k: pytest.fail("analytic table was silently ignored"))
    with pytest.raises(ForwardCapabilityError, match="analytic"):
        NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), request("coherent"))


def test_empty_analytic_descriptor_preserves_fixed_munk_capability():
    c = config()
    c.environment.ssp = SSPModel([], type="analytic")
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), request("coherent"))
    assert np.isfinite(result.pressure).all() and np.linalg.norm(result.pressure) > 0.
    assert result.diagnostics["ssp_representation"]["semantics"] == "fixed-analytic-munk"


def test_valid_quad_scene_consumes_its_matrix_and_declares_reference_column():
    c = config()
    c.solver.beam_type = "geometric_gaussian"
    c.environment.ssp = SSPModel([SSPLayer(0.,1500.), SSPLayer(500.,1500.)], type="quad-2d",
        ranges=[0.,100.,300.], c_matrix=[[1500.,1510.,1530.],[1500.,1510.,1530.]])
    model = NativeBellhopForwardModel(c.solver)
    scene = ForwardScenario.from_simulation_config(c)
    result = model.run(scene, request("coherent"))
    changed = deepcopy(scene)
    changed.environment.ssp.c_matrix = [[1500.,1530.,1590.],[1500.,1530.,1590.]]
    other = model.run(changed, request("coherent"))
    assert np.linalg.norm(result.pressure-other.pressure)/np.linalg.norm(result.pressure) > 1e-3
    assert result.diagnostics["ssp_representation"]["semantics"] == "depth-range-matrix"


@pytest.mark.parametrize("change", ["missing", "shape", "unordered", "nonfinite", "negative", "reference"])
def test_invalid_quad_inputs_do_not_reach_interpolation(change, monkeypatch):
    c = config()
    ssp = SSPModel([SSPLayer(0.,1500.), SSPLayer(500.,1500.)], type="quad-2d",
        ranges=[0.,100.], c_matrix=[[1500.,1510.],[1500.,1510.]])
    if change == "missing": ssp.ranges = None
    elif change == "shape": ssp.c_matrix = [[1500.,1510.]]
    elif change == "unordered": ssp.ranges = [0.,0.]
    elif change == "nonfinite": ssp.c_matrix[0][1] = np.nan
    elif change == "negative": ssp.c_matrix[0][1] = -1.
    else: ssp.data[0].c = 1400.
    c.environment.ssp = ssp
    monkeypatch.setattr(Simulation, "__init__", lambda *a, **k: pytest.fail("invalid quad reached solver"))
    with pytest.raises((ValueError, ForwardCapabilityError)):
        NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), request("coherent"))


def auto_config():
    c = config()
    c.solver = BellhopConfig((-20.,20.), num_beams=0, step_size=2.)
    c.environment.ssp.data = [SSPLayer(0.,600.), SSPLayer(500.,3000.)]
    c.geometry.source.depths = [50.,350.]
    return c


def test_raw_automatic_ray_fans_are_resolved_for_each_source():
    c = auto_config()
    rays = PyBellhop(c).run_ray_tracing()
    reference = []
    counts = []
    for depth in c.geometry.source.depths:
        one = deepcopy(c)
        one.geometry.source.depths = [depth]
        result = PyBellhop(one).run_ray_tracing()
        reference.extend(result)
        counts.append(len(result))
    assert counts[0] != counts[1]
    assert len(rays) == len(reference)
    for a,b in zip(rays, reference):
        for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
    assert c.solver.num_beams == 0


def test_canonical_ray_source_groups_match_actual_flat_layout():
    c = auto_config()
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),
        ForwardRequest(frozenset({ForwardOutput.RAYS})))
    groups = result.diagnostics["ray_source_groups"]
    assert len(groups) == 2
    for source_index, group in enumerate(groups):
        one = deepcopy(c)
        one.geometry.source.depths = [c.geometry.source.depths[source_index]]
        expected = PyBellhop(one).run_ray_tracing()
        actual = result.rays[group["start"]:group["stop"]]
        assert len(actual) == len(expected) == group["ray_count"]
        assert group["source_depth_m"] == one.geometry.source.depths[0]


def test_numpy_source_depth_axis_is_a_supported_numeric_vector():
    c = config()
    c.geometry.source.depths = np.array(c.geometry.source.depths)
    scene = ForwardScenario.from_simulation_config(c)
    result = NativeBellhopForwardModel(c.solver).run(scene, request("coherent"))
    assert result.pressure.shape[0] == 2


def test_failed_ray_rerun_clears_the_old_paths(monkeypatch):
    c = auto_config()
    sim = Simulation(c)
    sim.run()
    def fail(*args, **kwargs): raise RuntimeError("new ray failure")
    monkeypatch.setattr(PyBellhop, "run_ray_tracing", fail)
    with pytest.raises(RuntimeError, match="new ray failure"): sim.run()
    assert sim.ray_paths is None
    with pytest.raises(RuntimeError): sim.plot_rays()


def test_saved_ray_records_use_actual_per_source_angles_and_bounces(tmp_path):
    from pyacoustics.solvers.external_io import read_at_ray_records
    c = auto_config()
    sim = Simulation(c)
    actual = sim.run(save_ray_path=tmp_path/"combined.ray")
    records = read_at_ray_records(tmp_path/"combined.ray")
    assert len(actual) == len(records)
    expected = []
    for si, depth in enumerate(c.geometry.source.depths):
        one = deepcopy(c)
        one.geometry.source.depths = [depth]
        single = Simulation(one)
        single.run(save_ray_path=tmp_path/f"source{si}.ray")
        expected.extend(read_at_ray_records(tmp_path/f"source{si}.ray"))
    for record, reference in zip(records, expected):
        assert record.launch_angle_deg == reference.launch_angle_deg
        assert record.num_top_bounces == reference.num_top_bounces
        assert record.num_bottom_bounces == reference.num_bottom_bounces
        np.testing.assert_array_equal(record.ranges_m, reference.ranges_m)
        np.testing.assert_array_equal(record.depths_m, reference.depths_m)
