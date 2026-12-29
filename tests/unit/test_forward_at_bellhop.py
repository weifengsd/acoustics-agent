"""Canonical AT Bellhop query policies, actual fields and early failure gates."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.forward import (ForwardCapabilityError, ForwardOutput, ForwardRequest, ForwardScenario,
                                NativeBellhopForwardModel, RunGrid)
from pyacoustics.forward_at_bellhop import ATBellhopForwardModel, point_halo
from pyacoustics.models import create_forward_model, scenario_fingerprint
from pyacoustics.schema import SourceModel, ReceiverModel
from pyacoustics.solvers.external import ExternalSolver


def binary_directory():
    value = os.environ.get("AT_BIN_PATH")
    if value is None or not any((Path(value)/name).exists() for name in ("bellhop", "bellhop.exe")):
        pytest.skip("AT_BIN_PATH with Bellhop is required")
    return Path(value)


def config(beam="cerveny_cartesian"):
    c = water_config(beam=beam, step_m=.25)
    c.frequency = 200.
    c.geometry.source.depths = [50., 100.]
    c.geometry.receivers.ranges = [100., 250.]
    c.geometry.receivers.depths = [50., 100.]
    c.solver.num_beams = 21
    c.solver.angles = (-20., 20.)
    return c


def intensity_request():
    return ForwardRequest(frozenset({ForwardOutput.INTENSITY, ForwardOutput.TL}))


@pytest.mark.parametrize("beam", ["cerveny_cartesian", "cerveny_ray_centered"])
@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
def test_actual_guarded_fields_match_native_at_all_original_points(beam, mode):
    c = config(beam)
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    before = scenario_fingerprint(scene)
    model = ATBellhopForwardModel(c.solver, mode_addition=mode, at_bin_path=binary_directory(), timeout_s=10.)
    request = ForwardRequest.coherent_field() if mode == "coherent" else intensity_request()
    result = model.run(scene, request)
    values = result.pressure if mode == "coherent" else result.intensity
    assert values.shape == (2, 2, 2, 2)
    assert result.field_axes == ("frequency", "source_depth", "receiver_depth", "range")
    for fi, frequency in enumerate(scene.frequency_grid_hz):
        one = replace(scene, frequency_hz=frequency, frequencies_hz=None)
        native = NativeBellhopForwardModel(c.solver, mode_addition=mode).run(one, request)
        expected = native.pressure if mode == "coherent" else native.intensity
        assert np.linalg.norm(values[fi]-expected)/np.linalg.norm(expected) < 1e-3
    if mode != "coherent":
        assert result.pressure is None and result.transfer_function is None
        assert not np.iscomplexobj(result.intensity)
    else:
        np.testing.assert_array_equal(result.pressure, result.transfer_function)
    assert result.diagnostics["external_runs"] == 16
    assert all(row["trace_range_m"] == 275. for row in result.provenance["runs"])
    assert all(row["target_indices"] == [1] for row in result.provenance["runs"])
    assert scenario_fingerprint(scene) == before
    json.dumps(result.provenance)


def test_literal_policy_retains_the_original_cerveny_grid_failure():
    c = config()
    c.geometry.source.depths = [100.]
    scene = ForwardScenario.from_simulation_config(c)
    model = ATBellhopForwardModel(c.solver, mode_addition="incoherent", at_bin_path=binary_directory(), receiver_grid_policy="literal")
    literal = model.run(scene, intensity_request())
    guarded = ATBellhopForwardModel(c.solver, mode_addition="incoherent", at_bin_path=binary_directory()).run(scene, intensity_request())
    assert literal.diagnostics["external_runs"] == 1
    assert np.all(literal.intensity[..., 0] == 0.)
    assert np.linalg.norm(literal.intensity-guarded.intensity) > 0.
    assert literal.diagnostics["receiver_grid_policy"] == "literal"


def test_fractional_and_duplicate_axes_label_executed_positions():
    c = config("geometric_hat")
    c.geometry.source.depths = [50.123456789]
    c.geometry.receivers.ranges = [250.23456789, 100.123456789, 250.23456789]
    c.geometry.receivers.depths = [75.123456789, 75.123456789]
    scene = ForwardScenario.from_simulation_config(c)
    result = ATBellhopForwardModel(c.solver, at_bin_path=binary_directory()).run(scene, ForwardRequest.coherent_field())
    assert result.pressure.shape == (1, 1, 2, 3)
    np.testing.assert_array_equal(result.pressure[..., 0], result.pressure[..., 2])
    np.testing.assert_array_equal(result.pressure[:, :, 0], result.pressure[:, :, 1])
    np.testing.assert_array_equal(result.receiver_depths_m, np.array(c.geometry.receivers.depths, dtype=np.float32).astype(float))
    assert result.provenance["requested_ranges_m"] == c.geometry.receivers.ranges
    np.testing.assert_allclose(result.ranges_m, c.geometry.receivers.ranges, rtol=0., atol=1e-12)
    assert result.diagnostics["external_runs"] == 2


def test_factory_and_coherent_intensity_do_not_change_native_default():
    from pyacoustics.benchmarks.ocean import ocean_case
    assert create_forward_model("bellhop").model_id == "native-bellhop"
    model = create_forward_model("bellhop", provider="at", beams=21, step_m=2.,
        angle_min_deg=-20., angle_max_deg=20., at_bin_path=binary_directory())
    scene = ocean_case("pekeris100")
    scene = replace(scene, source=SourceModel([100.]), receivers=ReceiverModel([500.], [100.]), run_grid=RunGrid((500.,), (100.,)))
    result = model.run(scene, ForwardRequest(frozenset({ForwardOutput.PRESSURE, ForwardOutput.INTENSITY})))
    np.testing.assert_array_equal(result.intensity, abs(result.pressure)**2)
    assert result.diagnostics["intensity_definition"] == "coherent-magnitude-squared"


@pytest.mark.parametrize("option,value", [("max_external_runs", 0), ("max_external_runs", True),
    ("max_guard_points", 2), ("receiver_grid_policy", "auto"), ("timeout_s", -1.), ("max_output_mib", np.inf)])
def test_invalid_execution_controls_reject(option, value):
    with pytest.raises(ValueError):
        ATBellhopForwardModel(config().solver, **{option:value})


@pytest.mark.parametrize("option,value", [("beam_batch_size", 1), ("max_beam_state_mib", 512.),
    ("receiver_grid", "irregular"), ("cerveny_component", "V"), ("beam_type", "geometric_gaussian_ray_centered")])
def test_unconsumed_solver_controls_reject(option, value):
    c = config()
    setattr(c.solver, option, value)
    with pytest.raises(ForwardCapabilityError):
        ATBellhopForwardModel(c.solver)


@pytest.mark.parametrize("mode", ["incoherent", "semicoherent"])
def test_sgb_intensity_is_not_replaced_by_a_different_algorithm(mode):
    with pytest.raises(ForwardCapabilityError):
        ATBellhopForwardModel(config("simple_gaussian").solver, mode_addition=mode)


@pytest.mark.parametrize("change", ["bearing", "binding", "source_xy", "roughness", "density", "ignored_ssp", "unused_absorption", "title", "shear_loss"])
def test_scene_consumption_errors_fail_before_execution(change, monkeypatch):
    c = config()
    scene = ForwardScenario.from_simulation_config(c)
    if change == "bearing":
        scene = replace(scene, receivers=replace(scene.receivers, bearings_deg=[0.]), run_grid=replace(scene.run_grid, bearings_deg=(0.,)))
    elif change == "binding": scene = replace(scene, input_binding="foreign-case")
    elif change == "source_xy": scene.source.x = [1.]
    elif change == "roughness": scene.environment.bottom.rms_roughness_m = .1
    elif change == "density": scene.environment.ssp.data[0].density = 1.01
    elif change == "ignored_ssp": scene.environment.ssp.x = [1.]
    elif change == "unused_absorption": scene.environment.absorption_ph = 7.
    elif change == "shear_loss":
        scene.environment.bottom = replace(scene.environment.bottom, type="acousto-elastic", c_p=1800., density=1.8, c_s=0., attenuation_s=.5)
    else: scene = replace(scene, name="bad\nENV")
    monkeypatch.setattr(ExternalSolver, "run_command", lambda *a, **k: pytest.fail("invalid scene reached AT"))
    with pytest.raises((ForwardCapabilityError, ValueError)):
        ATBellhopForwardModel(c.solver).run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("limits", [{"max_output_mib":1e-8}, {"max_external_runs":1}])
def test_work_budgets_fail_before_external_resolution(limits):
    c = config()
    model = ATBellhopForwardModel(c.solver, at_bin_path="/missing/at", **limits)
    with pytest.raises(ForwardCapabilityError):
        model.run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())


def test_halo_preserves_target_and_rejects_dangerous_allocations():
    np.testing.assert_array_equal(point_halo(100., .25, 3), [99.5, 100., 100.5])
    assert point_halo(.1, .25, 100)[1] == .1
    with pytest.raises(ForwardCapabilityError): point_halo(1e-300, .25, 100)
    with pytest.raises(ValueError): point_halo(1e20, 1e-8, 100)


def test_unsupported_requests_and_explicit_missing_binary_do_not_fall_back():
    c = config()
    scene = ForwardScenario.from_simulation_config(c)
    model = ATBellhopForwardModel(c.solver, at_bin_path="/missing/at")
    with pytest.raises(ForwardCapabilityError):
        model.run(scene, ForwardRequest(frozenset({ForwardOutput.MODES})))
    with pytest.raises(RuntimeError, match="no path fallback"):
        model.run(scene, ForwardRequest.coherent_field())


def test_late_external_failure_does_not_publish_partial_fields(monkeypatch):
    c = config()
    scene = ForwardScenario.from_simulation_config(c)
    original = ExternalSolver.run_command
    calls = []
    def execute(runner, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("late AT failure")
        return original(runner, *args, **kwargs)
    monkeypatch.setattr(ExternalSolver, "run_command", execute)
    with pytest.raises(RuntimeError, match="late AT failure"):
        ATBellhopForwardModel(c.solver, at_bin_path=binary_directory()).run(scene, ForwardRequest.coherent_field())
    assert len(calls) == 2


@pytest.mark.parametrize("corruption", ["frequency", "source", "depth", "range", "shape", "nonfinite", "phase", "source_xy", "bearing"])
def test_corrupted_external_results_are_not_published(corruption, monkeypatch):
    from pyacoustics.solvers import external_io
    original = external_io.read_at_shd_full
    def read(path):
        shade = original(path)
        if corruption == "frequency": return replace(shade, frequency_vector_hz=np.array([999.]))
        if corruption == "source": return replace(shade, source_depths_m=shade.source_depths_m+1.)
        if corruption == "depth": return replace(shade, receiver_depths_m=shade.receiver_depths_m+1.)
        if corruption == "range": return replace(shade, receiver_ranges_m=shade.receiver_ranges_m+1.)
        if corruption == "source_xy": return replace(shade, source_x_m=np.array([1.]))
        if corruption == "bearing": return replace(shade, bearings_deg=np.array([10.]))
        data = shade.pressure_frequency_full.copy()
        if corruption == "shape": data = data[..., :1]
        elif corruption == "nonfinite": data.flat[0] = np.nan
        else: data.flat[0] += 1j
        return replace(shade, pressure_frequency_full=data)
    monkeypatch.setattr(external_io, "read_at_shd_full", read)
    c = config()
    with pytest.raises(RuntimeError):
        ATBellhopForwardModel(c.solver, mode_addition="incoherent", at_bin_path=binary_directory()).run(
            ForwardScenario.from_simulation_config(c), intensity_request())


def test_explicit_trace_box_is_independent_of_query_grid(tmp_path):
    from pyacoustics.solvers.external_io import generate_at_bellhop_env
    c = config()
    c.geometry.receivers.ranges = [99.5, 100., 100.5]
    generate_at_bellhop_env(c, tmp_path/"case.env", trace_range_m=275.)
    assert "0.25 240.0 0.275" in (tmp_path/"case.env").read_text()
    for value in [0., -1., np.nan, np.inf, True]:
        with pytest.raises(ValueError): generate_at_bellhop_env(c, tmp_path/"bad.env", trace_range_m=value)


def test_factory_rejects_mixed_controls_and_keeps_metadata_serializable():
    c = config()
    with pytest.raises(TypeError): create_forward_model("bellhop", provider="at", solver=c.solver, beams=21)
    c.solver.num_beams = np.int64(21)
    c.solver.step_size = np.float64(.25)
    c.geometry.source.depths = [50.]
    c.geometry.receivers.depths = [50.]
    c.geometry.receivers.ranges = [100.]
    result = create_forward_model("bellhop", provider="at", solver=c.solver, at_bin_path=binary_directory()).run(
        ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
    json.dumps(result.provenance)


def test_surface_semicoherent_source_is_supported_without_fake_floor_energy():
    c = config()
    c.geometry.source.depths = [0.]
    result = ATBellhopForwardModel(c.solver, mode_addition="semicoherent", at_bin_path=binary_directory()).run(
        ForwardScenario.from_simulation_config(c), intensity_request())
    assert np.all(result.intensity == 0.) and np.all(result.transmission_loss_db == 300.)
    c.geometry.source.depths = [1e-50]
    with pytest.raises(ValueError, match="round onto the surface"):
        ATBellhopForwardModel(c.solver, at_bin_path="/missing/at").run(
            ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())


def test_sidecar_identity_and_runtime_input_integrity(monkeypatch):
    c = config("geometric_hat")
    c.geometry.source.depths = [50.]
    c.geometry.source.beam_pattern = [(-90., -12.), (0., 0.), (90., -12.)]
    c.geometry.receivers.ranges = [250.]
    c.geometry.receivers.depths = [100.]
    scene = ForwardScenario.from_simulation_config(c)
    model = ATBellhopForwardModel(c.solver, at_bin_path=binary_directory(), timeout_s=10.)
    result = model.run(scene, ForwardRequest.coherent_field())
    assert "case.sbp" in result.provenance["runs"][0]["input_artifact_sha256"]
    original = ExternalSolver.run_command
    def mutate(runner, *args, **kwargs):
        value = original(runner, *args, **kwargs)
        path = Path(kwargs["cwd"])/"case.sbp"
        path.write_text(path.read_text()+"\n")
        return value
    monkeypatch.setattr(ExternalSolver, "run_command", mutate)
    with pytest.raises(RuntimeError, match="inputs changed"):
        model.run(scene, ForwardRequest.coherent_field())
