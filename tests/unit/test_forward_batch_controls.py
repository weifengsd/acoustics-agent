"""Unified native controls must be consumed, recorded and validated."""
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.config import ConfigLoader
from pyacoustics.forward import (ForwardCapabilityError, ForwardOutput, ForwardRequest,
                                ForwardScenario, NativeBellhopForwardModel)
from pyacoustics.models import RayControls, create_forward_model
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.resources import BeamStateBudgetError


def common_config():
    config = water_config(loss=0., beam="geometric_hat", step_m=2.)
    config.frequency = 200.
    config.environment.attenuation_units = "W"
    config.environment.bottom.type = "acousto-elastic"
    config.environment.bottom.c_p = 1800.
    config.environment.bottom.c_s = 0.
    config.environment.bottom.density = 1.8
    config.solver.num_beams = 21
    config.solver.angles = (-20., 20.)
    config.geometry.receivers.ranges = [100., 250.]
    config.geometry.receivers.depths = [50., 100., 150.]
    return config


def test_schema_loader_keeps_native_batch_control():
    config = common_config()
    config.solver.beam_batch_size = 3
    loaded = ConfigLoader.from_dict(asdict(config))
    assert loaded.solver.beam_batch_size == 3


@pytest.mark.parametrize("method,cache", [("compute_coherent_tl", "_coherent_ray_state_plan_cache"),
                                          ("compute_incoherent_tl", "_intensity_ray_state_plan_cache"),
                                          ("compute_semicoherent_tl", "_intensity_ray_state_plan_cache")])
def test_simulation_config_default_and_explicit_zero_override(method, cache):
    config = common_config()
    config.solver.beam_batch_size = 3
    sim = Simulation(config)
    r = np.asarray(config.geometry.receivers.ranges)
    z = np.asarray(config.geometry.receivers.depths)
    batched = getattr(sim, method)(r_grid=r, z_grid=z)
    assert len(getattr(sim, cache)) == 7
    whole = getattr(sim, method)(r_grid=r, z_grid=z, beam_batch_size=0)
    assert len(getattr(sim, cache)) == 1
    np.testing.assert_allclose(batched, whole, rtol=1e-12, atol=1e-10)
    assert config.solver.beam_batch_size == 3


def test_native_adapter_consumes_config_and_records_controls():
    config = common_config()
    config.solver.beam_batch_size = 3
    model = NativeBellhopForwardModel.from_simulation_config(config)
    config.solver.beam_batch_size = 8
    result = model.run(ForwardScenario.from_simulation_config(config), ForwardRequest.coherent_field())
    assert len(result.diagnostics["beam_state_plans"]) == 7
    assert result.diagnostics["beam_batch_size"] == 3
    assert result.provenance["controls"]["beam_batch_size"] == 3
    assert sum(p["beams"] for p in result.diagnostics["beam_state_plans"]) == 21


def test_registry_multifrequency_multisource_batching_matches_dense():
    config = common_config()
    config.geometry.source.depths = [50., 100.]
    scenario = replace(ForwardScenario.from_simulation_config(config), frequencies_hz=(200., 300.))
    controls = RayControls(beams=21, step_m=2., angle_min_deg=-20., angle_max_deg=20.)
    dense = create_forward_model("bellhop", **asdict(controls)).run(scenario, ForwardRequest.coherent_field())
    batch = create_forward_model("bellhop", **asdict(replace(controls, beam_batch_size=3))).run(scenario, ForwardRequest.coherent_field())
    assert batch.pressure.shape == (2, 2, 3, 2)
    np.testing.assert_allclose(batch.pressure, dense.pressure, rtol=1e-12, atol=1e-15)
    assert batch.provenance["controls"]["beam_batch_size"] == 3
    assert len(batch.diagnostics["runs"]) == 4
    for detail in batch.diagnostics["runs"]:
        assert detail["beam_batch_size"] == 3
        assert sum(p["beams"] for p in detail["beam_state_plans"]) == 21


def test_registry_can_run_same_fan_with_a_smaller_array_budget():
    config = common_config()
    scenario = ForwardScenario.from_simulation_config(config)
    kwargs = dict(beams=21, step_m=2., angle_min_deg=-20., angle_max_deg=20., max_beam_state_mib=1.)
    with pytest.raises(BeamStateBudgetError):
        create_forward_model("bellhop", **kwargs).run(scenario, ForwardRequest.coherent_field())
    result = create_forward_model("bellhop", **kwargs, beam_batch_size=3).run(scenario, ForwardRequest.coherent_field())
    assert np.isfinite(result.pressure).all()
    assert sum(p["beams"] for p in result.diagnostics["runs"][0]["beam_state_plans"]) == 21


@pytest.mark.parametrize("value", [-1, True, 1.5, np.nan, np.inf, "3", None])
def test_invalid_unified_batch_controls_fail_before_execution(value):
    with pytest.raises(ValueError, match="beam_batch_size"):
        create_forward_model("bellhop", beam_batch_size=value)
    config = common_config()
    config.solver.beam_batch_size = value
    with pytest.raises(ValueError, match="beam_batch_size"):
        NativeBellhopForwardModel(config.solver)


def test_rays_only_rejects_a_nonconsumed_synthesis_control():
    config = common_config()
    config.solver.beam_batch_size = 3
    with pytest.raises(ForwardCapabilityError, match="rays-only"):
        NativeBellhopForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),
            ForwardRequest(outputs=frozenset({ForwardOutput.RAYS})))


def test_batch_option_does_not_change_at_input(tmp_path):
    from pyacoustics.solvers.external_io import generate_at_bellhop_env
    config = common_config()
    generate_at_bellhop_env(config, tmp_path/"whole.env")
    config.solver.beam_batch_size = 3
    generate_at_bellhop_env(config, tmp_path/"batch.env")
    assert (tmp_path/"whole.env").read_bytes() == (tmp_path/"batch.env").read_bytes()


def test_native_cache_keeps_reduction_control_but_at_identity_does_not():
    from tools.audit_bellhop_gaussian_refinement import normalize
    first = asdict(common_config())
    second = deepcopy(first)
    second["solver"]["beam_batch_size"] = 3
    assert normalize(first) == normalize(second)
    assert normalize(first, native=True) != normalize(second, native=True)
    older = deepcopy(first)
    older["solver"].pop("beam_batch_size")
    assert normalize(first, native=True) == normalize(older, native=True)


def test_numpy_batch_integer_is_recorded_as_a_serializable_integer():
    import json
    model = create_forward_model("bellhop", beam_batch_size=np.int64(3))
    assert type(model.controls.beam_batch_size) is int
    json.dumps(asdict(model.controls))
    config = common_config()
    config.solver.beam_batch_size = np.int64(3)
    result = NativeBellhopForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config), ForwardRequest.coherent_field())
    assert type(result.provenance["controls"]["beam_batch_size"]) is int
    json.dumps(result.provenance)


def test_unsupported_diagnostic_does_not_get_misreported_as_rays_only():
    config = common_config()
    config.solver.beam_batch_size = 3
    with pytest.raises(ForwardCapabilityError, match="arrivals"):
        NativeBellhopForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),
            ForwardRequest(outputs=frozenset({ForwardOutput.ARRIVALS})))
