import numpy as np
import pytest

from pyacoustics.forward import (
    ForwardCapabilityError,
    ForwardOutput,
    ForwardRequest,
    ForwardScenario,
    RunGrid,
)
from pyacoustics.schema import (
    BoundaryCondition,
    EnvironmentModel,
    ReceiverModel,
    SourceModel,
    SSPLayer,
    SSPModel,
)
from pyacoustics.solvers.legacy.adapters import (
    SAGAExecutionSpec,
    SAGALegacyForwardModel,
    SAGAResponseKind,
)


class _Predictor:
    def __init__(self):
        self.initialized = False

    def initialize(self):
        self.initialized = True

    def predict(self, parameters):
        assert parameters == (1.0,)
        return np.asarray(
            [
                [[1.0 + 0.0j, 0.5 + 0.5j], [0.25 - 0.5j, 0.0 + 0.0j]],
                [[2.0 + 0.0j, 1.0 + 1.0j], [0.5 - 1.0j, 0.0 + 0.0j]],
            ]
        )


def _scenario():
    environment = EnvironmentModel(
        ssp=SSPModel(type="c-linear", data=[SSPLayer(0.0, 1500.0)]),
        bottom=BoundaryCondition(type="rigid", depth=100.0),
    )
    return ForwardScenario(
        environment=environment,
        source=SourceModel(depths=[25.0]),
        receivers=ReceiverModel(ranges=[100.0, 200.0], depths=[10.0, 20.0]),
        frequency_hz=100.0,
        frequencies_hz=(100.0, 200.0),
        run_grid=RunGrid.from_sequences([100.0, 200.0], [10.0, 20.0]),
    )


def _execution(kind=SAGAResponseKind.COMPLEX_PRESSURE):
    return SAGAExecutionSpec(
        model_id="saga-test",
        response_kind=kind,
        frequencies_hz=np.asarray([100.0, 200.0]),
        source_depths_m=np.asarray([25.0]),
        receiver_depths_m=np.asarray([10.0, 20.0]),
        ranges_m=np.asarray([100.0, 200.0]),
        legacy_format="test.dat",
    )


def test_saga_adapter_normalizes_multi_frequency_field_and_tl():
    predictor = _Predictor()
    model = SAGALegacyForwardModel(predictor, [1.0], _execution())
    result = model.run(
        model.bind_scenario(_scenario().environment), ForwardRequest.coherent_field()
    )

    assert predictor.initialized
    assert result.pressure.shape == (2, 1, 2, 2)
    assert result.field_axes == (
        "frequency",
        "source_depth",
        "receiver_depth",
        "range",
    )
    np.testing.assert_allclose(result.frequencies_hz, [100.0, 200.0])
    np.testing.assert_allclose(result.transfer_function, result.pressure)
    assert result.transmission_loss_db[0, 0, 1, 1] == 300.0


def test_saga_adapter_refuses_to_mislabel_specialized_outputs_as_pressure():
    model = SAGALegacyForwardModel(
        _Predictor(), [1.0], _execution(SAGAResponseKind.REFLECTION_COEFFICIENT)
    )

    with pytest.raises(ForwardCapabilityError, match="reflection_coefficient"):
        model.run(
            _scenario(), ForwardRequest(outputs=frozenset({ForwardOutput.PRESSURE}))
        )


def test_saga_zero_pressure_does_not_become_a_stronger_field():
    class QuietPredictor(_Predictor):
        def predict(self, parameters):
            return np.broadcast_to([1e-14, 0.], (2, 2, 2)).copy()
    model = SAGALegacyForwardModel(QuietPredictor(), [1.], _execution())
    result = model.run(model.bind_scenario(_scenario().environment), ForwardRequest.coherent_field())
    np.testing.assert_allclose(result.transmission_loss_db[0, 0, 0], [280., 300.])
    assert result.diagnostics["floor_count"] == 4


@pytest.mark.parametrize("coordinates", [[100.], [100.0001, 200.]])
def test_saga_adapter_rejects_broadcast_or_changed_coordinates(coordinates):
    from dataclasses import replace
    scenario = replace(_scenario(), run_grid=RunGrid.from_sequences(coordinates, [10., 20.]))
    with pytest.raises(ValueError, match="matching receiver ranges"):
        SAGALegacyForwardModel(_Predictor(), [1.], _execution()).run(scenario, ForwardRequest.coherent_field())


def test_saga_adapter_rejects_nonfinite_solver_output():
    class InvalidPredictor(_Predictor):
        def predict(self, parameters):
            return np.full((2, 2, 2), np.nan + 1j)
    model = SAGALegacyForwardModel(InvalidPredictor(), [1.], _execution())
    with pytest.raises(ValueError, match="nonfinite complex pressure"):
        model.run(model.bind_scenario(_scenario().environment), ForwardRequest.coherent_field())


def test_unbound_legacy_description_is_rejected_before_initialization():
    predictor = _Predictor()
    model = SAGALegacyForwardModel(predictor, [1.], _execution())
    with pytest.raises(ForwardCapabilityError, match="unchanged bound description"):
        model.run(_scenario(), ForwardRequest.coherent_field())
    assert not predictor.initialized


@pytest.mark.parametrize("change", ["speed", "bottom", "source_x", "source_pattern", "receiver", "frequency"])
def test_nested_replay_edits_are_rejected_before_initialization(change):
    from dataclasses import replace
    predictor = _Predictor()
    model = SAGALegacyForwardModel(predictor, [1.], _execution())
    scene = model.bind_scenario(_scenario().environment)
    if change == "speed":
        scene.environment.ssp.data[0].c += 1.
    elif change == "bottom":
        scene.environment.bottom.depth += 1.
    elif change == "source_x":
        scene.source.x = [20.]
    elif change == "source_pattern":
        scene.source.beam_pattern = [(0., -20.)]
    elif change == "receiver":
        scene.receivers.ranges[0] += 1.
    else:
        scene = replace(scene, frequency_hz=150.)
    with pytest.raises((ValueError, ForwardCapabilityError)):
        model.run(scene, ForwardRequest.coherent_field())
    assert not predictor.initialized


def test_rebinding_is_explicitly_descriptive_and_does_not_change_legacy_field():
    from copy import deepcopy
    model = SAGALegacyForwardModel(_Predictor(), [1.], _execution())
    description = _scenario().environment
    first = model.bind_scenario(description)
    changed = deepcopy(description)
    changed.ssp.data[0].c += 30.
    second = model.bind_scenario(changed)
    a = model.run(first, ForwardRequest.coherent_field())
    b = model.run(second, ForwardRequest.coherent_field())
    np.testing.assert_array_equal(a.pressure, b.pressure)
    assert a.provenance["execution_sha256"] == b.provenance["execution_sha256"]
    assert a.provenance["environment_description_sha256"] != b.provenance["environment_description_sha256"]
    assert b.diagnostics["public_environment_role"] == "frozen description, not solver input"
    changed.ssp.data[0].c += 50.
    assert second.environment.ssp.data[0].c != changed.ssp.data[0].c


def test_replay_binding_cannot_cross_parameter_vectors_or_execution_metadata():
    from dataclasses import replace
    model = SAGALegacyForwardModel(_Predictor(), [1.], _execution())
    scene = model.bind_scenario(_scenario().environment)
    for other in (
        SAGALegacyForwardModel(_Predictor(), [2.], _execution()),
        SAGALegacyForwardModel(_Predictor(), [1.], replace(_execution(), metadata={"case": "other"})),
    ):
        with pytest.raises(ForwardCapabilityError, match="unchanged bound description"):
            other.run(scene, ForwardRequest.coherent_field())


def test_coordinate_and_metadata_snapshots_cannot_be_changed_through_execution_property():
    execution = _execution()
    model = SAGALegacyForwardModel(_Predictor(), [1.], execution)
    scene = model.bind_scenario(_scenario().environment)
    execution.metadata["edited"] = True
    published = model.execution
    published.ranges_m[0] += 1.
    published.metadata["edited"] = True
    result = model.run(scene, ForwardRequest.coherent_field())
    np.testing.assert_array_equal(result.ranges_m, [100., 200.])
    assert "edited" not in result.diagnostics


def test_metadata_cannot_override_observed_response_diagnostics():
    from dataclasses import replace
    execution = replace(_execution(), metadata={"floor_count": -1, "response_kind": "fake"})
    model = SAGALegacyForwardModel(_Predictor(), [1.], execution)
    result = model.run(model.bind_scenario(_scenario().environment), ForwardRequest.coherent_field())
    assert result.diagnostics["floor_count"] == 2
    assert result.diagnostics["response_kind"] == "complex_pressure"


def test_returned_metadata_cannot_mutate_subsequent_replay_provenance():
    from dataclasses import replace
    model = SAGALegacyForwardModel(_Predictor(), [1.], replace(_execution(), metadata={"labels": [10., 20.]}))
    scene = model.bind_scenario(_scenario().environment)
    result = model.run(scene, ForwardRequest.coherent_field())
    result.diagnostics["labels"][0] = -1.
    result.provenance["parameter_values"][0] = -1.
    following = model.run(scene, ForwardRequest.coherent_field())
    assert following.diagnostics["labels"] == [10., 20.]
    assert following.provenance["parameter_values"] == [1.]
    assert following.provenance["adapter_version"] == "legacy-replay-1"


def test_specialized_legacy_output_metadata_matches_actual_units():
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    root = Path(__file__).resolve().parents[2] / "examples/forward_models"
    oasr = load_saga_case("oasr", root/"oasr.dat")
    assert oasr.response_kind is SAGAResponseKind.REFLECTION_LOSS_DB
    assert oasr.execution_spec().metadata["response_units"] == "dB"
    tpem = load_saga_case("tpem", root/"tpem.dat")
    spec = tpem.execution_spec()
    np.testing.assert_allclose(spec.frequencies_hz, tpem.environment.frequencies*1e6)
    assert spec.metadata["legacy_frequency_unit"] == "MHz"
    expected = (SAGAResponseKind.CLUTTER_POWER_DB if tpem.environment.options.clutter_power else
                SAGAResponseKind.ELECTROMAGNETIC_GAIN_DB if tpem.environment.field_type == 0 else
                SAGAResponseKind.ELECTROMAGNETIC_FIELD)
    assert spec.response_kind is expected


def test_parameterized_source_coordinates_match_the_actual_legacy_prediction():
    from dataclasses import replace
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    from pyacoustics.solvers.legacy.parameters import ParameterSpec, ParameterSpace
    path = Path(__file__).resolve().parents[2] / "examples/forward_models/snap.dat"
    case = load_saga_case("snap", path)
    original_source = case.environment.source_depths.copy()
    case = replace(case, parameters=ParameterSpace([ParameterSpec(8, 1, 20., 80., 7)]))
    adapter = case.to_forward_model([30.])
    scene = case.bind_scenario(_scenario().environment, values=[30.])
    np.testing.assert_array_equal(adapter.execution.source_depths_m, [30.])
    assert scene.source.depths == [30.]
    np.testing.assert_array_equal(case.environment.source_depths, original_source)


def test_case_factory_freezes_effective_environment_and_rejects_changed_case_bindings():
    from dataclasses import replace
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    from pyacoustics.solvers.legacy.parameters import ParameterSpec, ParameterSpace
    case = load_saga_case("snap", Path(__file__).resolve().parents[2] / "examples/forward_models/snap.dat")

    class SnapshotPredictor:
        def __init__(self, environment, parameters):
            self.environment = environment
            self.parameters = parameters
        def initialize(self):
            pass
        def predict(self, values):
            effective = self.environment.with_parameters(self.parameters, values)
            return np.full((len(effective.frequencies), len(effective.receiver_depths),
                            len(effective.receiver_ranges)), effective.water_speeds[0], dtype=complex)

    case = replace(case, model_factory=SnapshotPredictor,
                   parameters=ParameterSpace([ParameterSpec(8, 1, 20., 80., 7)]))
    adapter = case.to_forward_model([30.])
    scene = case.bind_scenario(_scenario().environment, values=[30.])
    first = adapter.run(scene, ForwardRequest.coherent_field())
    case.environment.water_speeds[0] += 50.
    second = adapter.run(scene, ForwardRequest.coherent_field())
    np.testing.assert_array_equal(first.pressure, second.pressure)
    with pytest.raises(ForwardCapabilityError, match="unchanged bound description"):
        case.to_forward_model([30.]).run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("name", ["snap", "snaprd", "oast", "orca", "prosim", "gama", "ramgeo"])
def test_all_pressure_case_bindings_keep_frequencies_and_coordinate_contract(name):
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    case = load_saga_case(name, Path(__file__).resolve().parents[2] / "examples/forward_models" / f"{name}.dat")
    adapter = case.to_forward_model()
    scene = case.bind_scenario(_scenario().environment)
    adapter._validate_scenario(scene)
    assert scene.input_binding is not None
    assert adapter.execution.metadata["legacy_environment_sha256"]


def test_case_binding_never_constructs_or_initializes_a_solver():
    from dataclasses import replace
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    case = load_saga_case("snap", Path(__file__).resolve().parents[2] / "examples/forward_models/snap.dat")
    def forbidden(*args):
        pytest.fail("Binding descriptive metadata constructed a numerical solver")
    case = replace(case, model_factory=forbidden)
    assert case.bind_scenario(_scenario().environment).input_binding
