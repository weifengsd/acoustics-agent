import numpy as np
import pytest

from pyacoustics.forward import (
    ForwardCapabilityError,
    ForwardOutput,
    ForwardRequest,
    ForwardScenario,
    NativeBellhopForwardModel,
    RunGrid,
)
from pyacoustics.schema import (
    BellhopConfig,
    BoundaryCondition,
    EnvironmentModel,
    GeometryModel,
    ReceiverModel,
    SimulationConfig,
    SourceModel,
    SSPLayer,
    SSPModel,
)


def _bellhop_config():
    return SimulationConfig(
        project="forward-contract",
        frequency=100.0,
        environment=EnvironmentModel(
            ssp=SSPModel(
                type="c-linear",
                data=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
            ),
            surface=BoundaryCondition(type="vacuum", depth=0.0),
            bottom=BoundaryCondition(type="rigid", depth=100.0),
        ),
        geometry=GeometryModel(
            source=SourceModel(depths=[50.0]),
            receivers=ReceiverModel(ranges=[100.0, 500.0], depths=[25.0, 50.0]),
        ),
        solver=BellhopConfig(angles=(-10.0, 10.0), num_beams=21, step_size=5.0),
    )


def test_forward_scenario_reuses_existing_physical_schema():
    config = _bellhop_config()

    scenario = ForwardScenario.from_simulation_config(config)

    assert scenario.environment is config.environment
    assert scenario.source is config.geometry.source
    assert scenario.receivers is config.geometry.receivers
    assert scenario.run_grid == RunGrid(ranges_m=(100.0, 500.0), depths_m=(25.0, 50.0))


def test_native_bellhop_adapter_returns_canonical_complex_field():
    config = _bellhop_config()
    scenario = ForwardScenario.from_simulation_config(config)
    model = NativeBellhopForwardModel.from_simulation_config(config)

    result = model.run(scenario, ForwardRequest.coherent_field())

    assert result.model_id == "native-bellhop-2d"
    assert result.pressure.shape == (1, 2, 2)
    assert result.pressure.dtype == np.complex128
    np.testing.assert_allclose(result.transfer_function, result.pressure)
    expected_tl = -20.0 * np.log10(np.maximum(np.abs(result.pressure), 1.0e-15))
    np.testing.assert_allclose(
        result.transmission_loss_db,
        expected_tl,
    )
    assert result.diagnostics["transmission_loss_floor_db"] == 300.0
    np.testing.assert_allclose(result.ranges_m, [100.0, 500.0])
    np.testing.assert_allclose(result.receiver_depths_m, [25.0, 50.0])


def test_native_bellhop_adapter_rejects_unavailable_diagnostics():
    config = _bellhop_config()
    model = NativeBellhopForwardModel.from_simulation_config(config)

    with pytest.raises(ForwardCapabilityError, match="modes"):
        model.run(
            ForwardScenario.from_simulation_config(config),
            ForwardRequest(outputs=frozenset({ForwardOutput.MODES})),
        )


def test_single_frequency_adapter_does_not_silently_drop_frequency_grid():
    from dataclasses import replace
    config = _bellhop_config()
    scenario = replace(ForwardScenario.from_simulation_config(config), frequencies_hz=(100., 200.))
    with pytest.raises(ForwardCapabilityError, match="one frequency"):
        NativeBellhopForwardModel(config.solver).run(scenario, ForwardRequest.coherent_field())
