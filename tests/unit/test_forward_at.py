from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import os

import numpy as np
import pytest

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardCapabilityError, ForwardOutput, ForwardRequest, ForwardScenario, RunGrid
from pyacoustics.forward_at import ATKrakenForwardModel
from pyacoustics.models import create_forward_model, MODEL_PROVIDERS, scenario_fingerprint, compile_kraken_scenario, KrakenControls
from pyacoustics.schema import ReceiverModel, SourceModel, KrakenConfig


def scene():
    base = ocean_case("pekeris100")
    return replace(base, frequency_hz=80., frequencies_hz=(80., 120.), source=SourceModel([50., 120.]),
                   receivers=ReceiverModel([500., 1000.], [50., 100.]), run_grid=RunGrid((500., 1000.), (50., 100.)))


def at_bin():
    path = os.environ.get("AT_BIN_PATH")
    if path is None: pytest.skip("AT_BIN_PATH is required")
    path = Path(path)
    if not all(any((path/name).exists() for name in names) for names in [("krakenc", "krakenc.exe"), ("field", "field.exe")]):
        pytest.skip("AT KRAKENC/Field executables unavailable")
    return path


def test_provider_selection_is_explicit_and_native_default_is_preserved():
    assert create_forward_model("kraken").model_id == "native-kraken"
    assert create_forward_model("kraken", provider="at").model_id == "at-kraken"
    assert MODEL_PROVIDERS["kraken"] == ("native", "at")
    with pytest.raises(ForwardCapabilityError, match="no canonical provider"):
        create_forward_model("snap", provider="at")
    with pytest.raises(TypeError):
        create_forward_model("kraken", provider="at", scan_points=10)
    with pytest.raises(TypeError):
        create_forward_model("kraken", at_bin_path="unused")


def test_at_provider_literal_axes_negative_phasor_and_shared_scene_match_native():
    value = scene()
    before = scenario_fingerprint(value)
    output = create_forward_model("kraken", provider="at", depth_step_m=.5, max_modes=100, at_bin_path=at_bin()).run(value, ForwardRequest.coherent_field())
    native = create_forward_model("kraken", depth_step_m=.5, max_modes=100).run(value, ForwardRequest.coherent_field())
    assert output.pressure.shape == (2, 2, 2, 2)
    assert output.field_axes == ("frequency", "source_depth", "receiver_depth", "range")
    assert output.diagnostics["phase_convention"] == native.diagnostics["phase_convention"] == "exp(-i omega t)"
    assert output.provenance["scenario_sha256"] == before == scenario_fingerprint(value)
    error = np.linalg.norm(output.pressure-native.pressure)/np.linalg.norm(output.pressure)
    assert error < 1e-3
    np.testing.assert_array_equal(output.transfer_function, output.pressure)
    np.testing.assert_allclose(output.transmission_loss_db, -20*np.log10(np.maximum(abs(output.pressure), 1e-15)))
    assert output.diagnostics["literal_receiver_grid"]
    assert len(output.provenance["binaries"]) == 2 and len(output.provenance["source_sha256"]) >= 7


def test_direct_provider_incoherent_request_has_no_complex_pressure():
    provider = ATKrakenForwardModel(KrakenConfig(phase_speed_limits=(1500., 1800.), n_mesh_points=400, field_option="RA I"), at_bin_path=at_bin())
    with pytest.raises(ForwardCapabilityError):
        provider.run(scene(), ForwardRequest.coherent_field())
    result = provider.run(scene(), ForwardRequest(frozenset({ForwardOutput.INTENSITY, ForwardOutput.TL})))
    assert result.pressure is None and result.transfer_function is None
    assert result.intensity.shape == (2, 2, 2, 2)
    assert result.diagnostics["phase_convention"] is None
    np.testing.assert_allclose(result.transmission_loss_db, -10*np.log10(np.maximum(result.intensity, 1e-30)))


def test_direct_provider_restores_permuted_duplicate_receiver_coordinates():
    value = replace(scene(), receivers=ReceiverModel([1000., 500., 500.], [100., 50., 100.]),
                     run_grid=RunGrid((1000., 500., 500.), (100., 50., 100.)))
    provider = ATKrakenForwardModel(KrakenConfig(phase_speed_limits=(1500., 1800.), n_mesh_points=400), at_bin_path=at_bin())
    output = provider.run(value, ForwardRequest.coherent_field())
    assert output.pressure.shape == (2, 2, 3, 3)
    np.testing.assert_array_equal(output.pressure[:, :, 0], output.pressure[:, :, 2])
    np.testing.assert_array_equal(output.pressure[:, :, :, 1], output.pressure[:, :, :, 2])
    np.testing.assert_array_equal(output.ranges_m, value.run_grid.ranges_m)


@pytest.mark.parametrize("change", ["bearing", "binding", "source_xy", "density", "roughness", "unused_absorption", "coordinate", "frequency"])
def test_common_provider_rejects_unconsumed_input_before_any_at_run(change, monkeypatch):
    from pyacoustics.solvers.kraken import tl_parity
    value = deepcopy(scene())
    if change == "bearing":
        value = replace(value, run_grid=RunGrid(value.run_grid.ranges_m, value.run_grid.depths_m, (0.,)),
                         receivers=replace(value.receivers, bearings_deg=[0.]))
    elif change == "binding": value = replace(value, input_binding="replay")
    elif change == "source_xy": value.source.x = [1.]
    elif change == "density": value.environment.ssp.data[0].density = 1.05
    elif change == "roughness": value.environment.bottom.rms_roughness_m = .1
    elif change == "unused_absorption": value.environment.absorption_ph = 7.
    elif change == "coordinate": value.receivers.ranges[0] += 1
    else: value = replace(value, frequency_hz=100.)
    def unexpected(*args, **kwargs): pytest.fail("AT ran before input rejection")
    monkeypatch.setattr(tl_parity, "run_at_tl_grid", unexpected)
    with pytest.raises((ForwardCapabilityError, ValueError)):
        create_forward_model("kraken", provider="at").run(value, ForwardRequest.coherent_field())


@pytest.mark.parametrize("field,value", [("mesh_multiplier", [1, 2]), ("single_mesh_accuracy", "defect-corrected"),
                                      ("field_profile_ranges_km", [0., 1.]), ("field_receiver_range_offsets_m", [1.])])
def test_direct_at_provider_refuses_native_only_or_unrepresented_controls(field, value):
    solver = KrakenConfig(phase_speed_limits=(1500., 1800.))
    setattr(solver, field, value)
    with pytest.raises(ForwardCapabilityError): ATKrakenForwardModel(solver)


def test_provider_budget_and_unsupported_outputs_fail_without_an_executable(monkeypatch):
    from pyacoustics.solvers.kraken import tl_parity
    def unexpected(*args, **kwargs): pytest.fail("AT ran before output/budget rejection")
    monkeypatch.setattr(tl_parity, "run_at_tl_grid", unexpected)
    provider = create_forward_model("kraken", provider="at", max_output_mib=1e-7)
    with pytest.raises(ForwardCapabilityError, match="max_output_mib"):
        provider.run(scene(), ForwardRequest.coherent_field())
    with pytest.raises(ForwardCapabilityError):
        provider.run(scene(), ForwardRequest(frozenset({ForwardOutput.RAYS})))


def test_from_simulation_config_retains_frequency_identity():
    value = scene()
    config = compile_kraken_scenario(value, KrakenControls())
    config.solver.frequencies_hz = [80., 120.]
    mapped = ForwardScenario.from_simulation_config(config)
    assert mapped.frequency_grid_hz == (80., 120.)
    assert config.solver.frequencies_hz == [80., 120.]


def test_fractional_coordinates_label_executed_positions_and_preserve_request():
    value = replace(scene(), source=SourceModel([50.123456789]), receivers=ReceiverModel([500.123456789, 1000.987654321], [75.123456789]),
                     run_grid=RunGrid((500.123456789, 1000.987654321), (75.123456789,)))
    before = scenario_fingerprint(value)
    result = create_forward_model("kraken", provider="at", at_bin_path=at_bin(), depth_step_m=.5).run(value, ForwardRequest.coherent_field())
    np.testing.assert_array_equal(result.source_depths_m, np.asarray(value.source.depths, dtype=np.float32).astype(float))
    np.testing.assert_array_equal(result.receiver_depths_m, np.asarray(value.run_grid.depths_m, dtype=np.float32).astype(float))
    assert result.provenance["requested_source_depths_m"] == value.source.depths
    assert result.provenance["requested_receiver_depths_m"] == list(value.run_grid.depths_m)
    assert scenario_fingerprint(value) == before
    assert result.provenance["execution_input_sha256"] != result.provenance["scenario_sha256"]


def test_rich_at_provider_consumes_water_loss_spline_and_volume_absorption():
    value = deepcopy(scene())
    value.environment.ssp.type = "spline"
    for point in value.environment.ssp.data:
        point.attenuation = .1
    value.environment.absorption_model = "thorp"
    config = KrakenConfig(phase_speed_limits=(1500., 1800.), n_mesh_points=400)
    result = create_forward_model("kraken", provider="at", solver=config, at_bin_path=at_bin()).run(value, ForwardRequest.coherent_field())
    assert result.pressure.shape == (2, 2, 2, 2) and np.isfinite(result.pressure).all()
    assert "krakenc" in result.provenance["binaries"]


def test_numpy_input_fingerprint_is_value_based_not_object_repr():
    from pyacoustics.models import input_fingerprint
    assert input_fingerprint({"values": np.array([1., 2.])}) == input_fingerprint({"values": [1., 2.]})
    assert input_fingerprint({"count": np.int64(3)}) == input_fingerprint({"count": 3})
