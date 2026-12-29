"""AT 3D fields: all canonical axes, actual oracle identity and failure recovery."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.forward import ForwardCapabilityError, ForwardOutput, ForwardRequest, ForwardScenario
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.forward_at_bellhop3d import ATBellhop3DForwardModel, FIELD_AXES
from pyacoustics.models import MODEL_PROVIDERS, create_forward_model, scenario_fingerprint
from pyacoustics.schema import Bathymetry3DModel, SSPModel
from pyacoustics.solvers.external import ExternalSolver
from pyacoustics.solvers.external_io import generate_at_bellhop3d_env, read_at_shd_full, read_at_bathymetry_3d, read_at_ssp3d, read_at_source_beam_pattern
from tests.unit.test_forward3d import small_config


def binary_directory():
    value = os.environ.get("AT_BIN_PATH")
    if value is None or not any((Path(value) / name).exists() for name in ("bellhop3d", "bellhop3d.exe")):
        pytest.skip("AT_BIN_PATH with Bellhop3D is required")
    return Path(value)


def request(mode):
    return ForwardRequest.coherent_field() if mode == "coherent" else ForwardRequest(frozenset({ForwardOutput.INTENSITY, ForwardOutput.TL}))


def case(kind="flat"):
    c = small_config()
    c.solver.box_x, c.solver.box_y, c.solver.box_z = 250., 250., 300.
    c.geometry.source.x, c.geometry.source.y, c.geometry.source.depths = [10., -5.], [0., 15.], [80., 100.]
    c.geometry.receivers.ranges = [200., 100., 200.]
    c.geometry.receivers.depths = [100., 80., 100.]
    c.geometry.receivers.bearings_deg = [10., -10., 10.]
    if kind == "terrain":
        c.environment.bottom.bathymetry_3d = Bathymetry3DModel([-500., 500.], [-500., 500.], [[180., 200.], [200., 220.]])
        c.environment.surface.altimetry_3d = Bathymetry3DModel([-500., 500.], [-500., 500.], [[0., 0.], [0., 0.]])
    if kind == "H":
        x, y, z = np.array([-500., 500.]), np.array([-500., 500.]), np.array([0., 200.])
        speed = 1500. + .001 * x[:, None, None] + .002 * y[None, :, None] + .02 * z[None, None, :]
        c.environment.ssp = SSPModel(data=[], type="hexahedral-3d", x=x.tolist(), y=y.tolist(), z=z.tolist(), c=speed.tolist())
    return c


@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
@pytest.mark.parametrize("kind", ["flat", "H", "terrain"])
@pytest.mark.parametrize("policy", ["literal", "independent"])
def test_complete_axes_fields_match_native_with_literal_requests(mode, kind, policy):
    c = case(kind)
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    original = scenario_fingerprint(scene)
    result = ATBellhop3DForwardModel(c.solver, mode_addition=mode, source_batch_policy=policy, at_bin_path=binary_directory()).run(scene, request(mode))
    reference = NativeBellhop3DForwardModel(c.solver, mode_addition=mode).run(scene, request(mode))
    actual = result.pressure if mode == "coherent" else result.intensity
    expected = reference.pressure if mode == "coherent" else reference.intensity
    assert actual.shape == (2, 2, 2, 2, 3, 3, 3) and result.field_axes == FIELD_AXES
    assert np.linalg.norm(expected) > 0.
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-3
    for coordinate in ("source_x_m", "source_y_m", "source_depths_m", "receiver_depths_m", "ranges_m", "bearings_deg"):
        np.testing.assert_array_equal(getattr(result, coordinate), getattr(reference, coordinate))
    if mode == "coherent":
        np.testing.assert_array_equal(result.pressure, result.transfer_function)
    else:
        assert result.pressure is None and result.transfer_function is None
        assert np.all(result.intensity >= 0) and not np.iscomplexobj(result.intensity)
        np.testing.assert_allclose(result.transmission_loss_db, -10 * np.log10(np.maximum(result.intensity, 1e-30)), atol=1e-13)
    count = 2 if policy == "literal" else 16
    assert result.diagnostics["external_runs"] == count and len(result.provenance["runs"]) == count
    if policy == "independent":
        assert {tuple(row["source_frequency_index"]) for row in result.provenance["runs"]} == set(np.ndindex(2, 2, 2, 2))
    assert result.provenance["scenario_sha256"] == original and scenario_fingerprint(scene) == original
    assert (result.provenance["auxiliary_nominal_profile"] is not None) == (kind == "H")
    json.dumps(result.provenance)


@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
def test_original_executable_field_is_restored_without_native_fallback(mode, tmp_path, monkeypatch):
    c = small_config(); c.geometry.source.x = [10.123456789]; c.geometry.source.y = [-15.123456789]
    c.geometry.source.depths = [100.123456789]
    c.geometry.receivers.depths = [50.123456789, 100.123456789]
    c.solver.box_x = c.solver.box_y = 250.; c.solver.box_z = 300.
    scene = ForwardScenario.from_simulation_config(c)
    def forbidden(*a, **k):
        pytest.fail("AT provider called native numerics")
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    monkeypatch.setattr(PyBellhop3D, "run_ray_tracing", forbidden)
    result = ATBellhop3DForwardModel(c.solver, mode_addition=mode, at_bin_path=binary_directory()).run(scene, request(mode))
    executed = deepcopy(c)
    executed.geometry.source.depths = result.source_depths_m.tolist()
    executed.geometry.receivers.depths = result.receiver_depths_m.tolist()
    executed.geometry.receivers.bearings_deg = sorted(c.geometry.receivers.bearings_deg)
    generate_at_bellhop3d_env(executed, tmp_path / "case.env", run_type={"coherent": "C", "incoherent": "I", "semicoherent": "S"}[mode], sidecar_precision=17)
    runner = ExternalSolver(executed, bin_path=binary_directory())
    binary = runner.bin_path / "bellhop3d"
    if not binary.exists(): binary = binary.with_suffix(".exe")
    runner.run_command([str(binary.resolve()), "case"], cwd=str(tmp_path))
    shade = read_at_shd_full(tmp_path / "case.shd")
    field = shade.pressure_frequency_full.transpose(0, 1, 2, 4, 3, 5, 6).astype(complex)
    assert np.all(result.source_depths_m != np.asarray(c.geometry.source.depths))
    if mode == "coherent": np.testing.assert_array_equal(result.pressure, field)
    else: np.testing.assert_array_equal(result.intensity, abs(field) ** 2)
    assert result.provenance["runs"][0]["input_artifact_sha256"]


def test_factory_and_source_control_isolation():
    c = small_config()
    at = create_forward_model("bellhop3d", provider="at", solver=c.solver, max_output_mib=10.)
    c.solver.step_size = 99.
    assert at._solver.step_size == 5. and at.max_output_mib == 10.
    assert MODEL_PROVIDERS["bellhop3d"] == ("native", "at")
    assert create_forward_model("bellhop3d", **as_controls()).model_id == "native-bellhop3d"
    assert create_forward_model("bellhop3d", provider="at", **as_controls()).model_id == "at-bellhop3d"
    with pytest.raises(TypeError): create_forward_model("bellhop3d", provider="at", solver=c.solver, step_size=5.)
    with pytest.raises(TypeError): create_forward_model("bellhop3d", provider="at", arrival_controls=object(), **as_controls())


def as_controls():
    return dict(elevation_angles=(-10., 10.), azimuth_angles=(-30., 30.), num_elevation_beams=5, num_azimuth_beams=5, step_size=5.)


@pytest.mark.parametrize("limits", [{"max_external_runs": 1}, {"max_output_mib": 1e-7}])
def test_budget_admission_before_external_execution(limits, monkeypatch):
    def forbidden(*a, **k): pytest.fail("Execution started before admission")
    monkeypatch.setattr(ExternalSolver, "run_command", forbidden)
    c = case()
    with pytest.raises((MemoryError, ForwardCapabilityError)):
        ATBellhop3DForwardModel(c.solver, **limits).run(replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.)), request("coherent"))


@pytest.mark.parametrize("mutate", [
    lambda c: setattr(c.environment, "absorption_ph", 7.),
    lambda c: setattr(c.environment.surface, "depth", 5.),
    lambda c: setattr(c.environment.bottom, "altimetry_3d", Bathymetry3DModel([-1., 1.], [-1., 1.], [[0., 0.], [0., 0.]])),
    lambda c: setattr(c.environment.bottom, "rms_roughness_m", .1),
    lambda c: setattr(c.environment.ssp, "c_matrix", [[1500., 1500.]]),
    lambda c: setattr(c.environment.ssp.data[0], "density", 1.01),
    lambda c: setattr(c.environment.ssp.data[0], "attenuation", -1.),
])
def test_unconsumed_or_invalid_physics_rejected_before_execution(mutate, monkeypatch):
    def forbidden(*a, **k): pytest.fail("Invalid physics reached execution")
    monkeypatch.setattr(ExternalSolver, "run_command", forbidden)
    c = small_config(); mutate(c)
    with pytest.raises((ValueError, ForwardCapabilityError)):
        ATBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), request("coherent"))


@pytest.mark.parametrize("output", [ForwardOutput.MODES])
def test_unsupported_diagnostics_fail_without_execution(output, monkeypatch):
    def forbidden(*a, **k): pytest.fail("Unsupported diagnostics reached execution")
    monkeypatch.setattr(ExternalSolver, "run_command", forbidden)
    c = small_config()
    with pytest.raises(ForwardCapabilityError):
        ATBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest(frozenset({output})))


@pytest.mark.parametrize("coordinate", ["source_x_m", "source_y_m", "source_depths_m", "frequency_vector_hz", "receiver_depths_m", "receiver_ranges_m", "bearings_deg"])
def test_returned_coordinate_identity_must_match_execution(coordinate, monkeypatch):
    from pyacoustics.solvers import external_io
    read = external_io.read_at_shd_full
    def corrupted(*args, **kwargs):
        result = read(*args, **kwargs)
        return replace(result, **{coordinate: getattr(result, coordinate) + 1.})
    monkeypatch.setattr(external_io, "read_at_shd_full", corrupted)
    c = small_config()
    with pytest.raises(RuntimeError, match="identity|coordinates"):
        ATBellhop3DForwardModel(c.solver, at_bin_path=binary_directory()).run(ForwardScenario.from_simulation_config(c), request("coherent"))


def test_late_external_failure_does_not_return_partial_fields_and_model_recovers(monkeypatch):
    c = case(); scene = ForwardScenario.from_simulation_config(c)
    model = ATBellhop3DForwardModel(c.solver, source_batch_policy="independent", at_bin_path=binary_directory())
    run = ExternalSolver.run_command
    calls = 0
    def late_failure(*a, **k):
        nonlocal calls
        calls += 1
        if calls == 2: raise RuntimeError("controlled second-source failure")
        return run(*a, **k)
    monkeypatch.setattr(ExternalSolver, "run_command", late_failure)
    before = scenario_fingerprint(scene)
    with pytest.raises(RuntimeError, match="second-source"):
        model.run(scene, request("coherent"))
    monkeypatch.setattr(ExternalSolver, "run_command", run)
    result = model.run(scene, request("coherent"))
    assert len(result.provenance["runs"]) == 8 and np.isfinite(result.pressure).all()
    assert scenario_fingerprint(scene) == before


def test_17_digit_sidecars_keep_h_boundary_and_pattern_values(tmp_path):
    c = case("H")
    from pyacoustics.schema import SSPLayer
    c.environment.ssp.data = [SSPLayer(0., 1500.), SSPLayer(200., 1500.)]
    c.environment.ssp.x = [-500.123456789123, 500.123456789123]
    c.environment.ssp.c[0][0][0] = 1500.123456789123
    c.environment.bottom.bathymetry_3d = Bathymetry3DModel([-500.123456789123, 500.123456789123], [-500., 500.], [[180.123456789123, 200.], [200., 220.]])
    c.geometry.source.x = np.array([10., 20.]); c.geometry.source.y = np.array([0., 15.])
    c.geometry.source.beam_pattern = [(-45.123456789123, -3.123456789123), (45.123456789123, 0.)]
    generate_at_bellhop3d_env(c, tmp_path / "fine.env", sidecar_precision=17)
    generate_at_bellhop3d_env(c, tmp_path / "legacy.env")
    h = read_at_ssp3d(tmp_path / "fine.ssp")
    np.testing.assert_allclose(h[0], c.environment.ssp.x, rtol=2e-16, atol=0.)
    np.testing.assert_array_equal(h[3], c.environment.ssp.c)
    b = read_at_bathymetry_3d(tmp_path / "fine.bty")
    np.testing.assert_array_equal(b.z_m, c.environment.bottom.bathymetry_3d.z)
    pattern = read_at_source_beam_pattern(tmp_path / "fine.sbp")
    np.testing.assert_array_equal(pattern.levels_db, [-3.123456789123, 0.])
    assert (tmp_path / "fine.ssp").read_bytes() != (tmp_path / "legacy.ssp").read_bytes()
    assert read_at_ssp3d(tmp_path / "legacy.ssp")[3][0, 0, 0] != c.environment.ssp.c[0][0][0]


@pytest.mark.parametrize("policy", ["literal", "independent"])
def test_duplicate_source_and_frequency_axes_remain_explicit(policy):
    c = small_config()
    c.geometry.source.x = [10., 10.]; c.geometry.source.y = [-5., -5.]; c.geometry.source.depths = [100.123456789, 100.123456789]
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 200.))
    result = ATBellhop3DForwardModel(c.solver, source_batch_policy=policy, at_bin_path=binary_directory()).run(scene, request("coherent"))
    assert result.pressure.shape[:4] == (2, 2, 2, 2)
    np.testing.assert_array_equal(result.pressure, np.broadcast_to(result.pressure[0, 0, 0, 0], result.pressure.shape))
    np.testing.assert_array_equal(result.frequencies_hz, [200., 200.])
    assert len(result.provenance["runs"]) == (2 if policy == "literal" else 16)


def test_missing_explicit_program_cannot_fall_back(tmp_path, monkeypatch):
    def forbidden(*a, **k): pytest.fail("Unavailable executable reached execution")
    monkeypatch.setattr(ExternalSolver, "run_command", forbidden)
    c = small_config()
    for path in (tmp_path, tmp_path / "missing"):
        with pytest.raises(RuntimeError, match="unavailable"):
            ATBellhop3DForwardModel(c.solver, at_bin_path=path).run(ForwardScenario.from_simulation_config(c), request("coherent"))


@pytest.mark.parametrize("kind", ["shape", "nan", "phase", "negative"])
def test_invalid_external_fields_are_rejected(kind, monkeypatch):
    from pyacoustics.solvers import external_io
    read = external_io.read_at_shd_full
    def corrupted(*a, **k):
        result = read(*a, **k)
        field = result.pressure_frequency_full.copy()
        if kind == "shape": field = field[..., :1]
        elif kind == "nan": field.flat[0] = np.nan
        elif kind == "phase": field.flat[0] = 1j
        else: field.flat[0] = -1.
        return replace(result, pressure_frequency_full=field)
    monkeypatch.setattr(external_io, "read_at_shd_full", corrupted)
    c = small_config()
    with pytest.raises(RuntimeError, match="incomplete|nonfinite|phase|negative"):
        ATBellhop3DForwardModel(c.solver, mode_addition="incoherent", at_bin_path=binary_directory()).run(ForwardScenario.from_simulation_config(c), request("incoherent"))


def test_actual_timeout_recovers_without_partial_field(tmp_path):
    program = tmp_path / "bellhop3d"
    program.write_text("#!/bin/sh\nexec /bin/sleep 3\n")
    program.chmod(0o700)
    c = small_config()
    model = ATBellhop3DForwardModel(c.solver, at_bin_path=tmp_path, timeout_s=.02)
    with pytest.raises(RuntimeError, match="exceeded timeout"):
        model.run(ForwardScenario.from_simulation_config(c), request("coherent"))
    model.at_bin_path = binary_directory()
    model.timeout_s = 10.
    assert np.isfinite(model.run(ForwardScenario.from_simulation_config(c), request("coherent")).pressure).all()


def test_lossless_h_auxiliary_env_speeds_do_not_replace_tensor_physics():
    from pyacoustics.schema import SSPLayer
    c = case("H"); c.geometry.source.x = [10.]; c.geometry.source.y = [15.]; c.geometry.source.depths = [100.]
    model = ATBellhop3DForwardModel(c.solver, at_bin_path=binary_directory())
    inferred = model.run(ForwardScenario.from_simulation_config(c), request("coherent"))
    c.environment.ssp.data = [SSPLayer(0., 7000.), SSPLayer(200., 8000.)]
    alternate = model.run(ForwardScenario.from_simulation_config(c), request("coherent"))
    np.testing.assert_array_equal(inferred.pressure, alternate.pressure)
    assert inferred.provenance["auxiliary_nominal_profile"] is not None
    assert alternate.provenance["auxiliary_nominal_profile"] is None


@pytest.mark.parametrize("source", [True, False])
@pytest.mark.parametrize("depth", [-1e-50, 200.000001])
def test_rounding_cannot_move_an_outside_depth_into_nominal_water(source, depth, monkeypatch):
    def forbidden(*a, **k): pytest.fail("Outside point reached AT execution")
    monkeypatch.setattr(ExternalSolver, "run_command", forbidden)
    c = small_config()
    if source: c.geometry.source.depths = [depth]
    else: c.geometry.receivers.depths = [depth]
    with pytest.raises(ValueError, match="depths|nonnegative|nominal"):
        ATBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), request("coherent"))
