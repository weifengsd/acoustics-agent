"""Fail-before-solve gates for duplicated coordinates and unconsumed fields."""
from copy import deepcopy
from dataclasses import fields, replace

import numpy as np
import pytest

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardCapabilityError, ForwardRequest, ForwardScenario, NativeBellhopForwardModel, RunGrid
from pyacoustics.models import CONTROL_TYPES, create_forward_model
from pyacoustics.schema import BellhopConfig, BoundaryCondition, EnvironmentModel, ReceiverModel, SourceModel, SSPModel, SSPLayer


COMMON_FIELDS = {
    ForwardScenario: {"environment", "source", "receivers", "frequency_hz", "run_grid", "name", "frequencies_hz", "input_binding"},
    RunGrid: {"ranges_m", "depths_m", "bearings_deg"},
    EnvironmentModel: {"ssp", "bottom", "surface", "attenuation_units", "absorption_model",
                       "absorption_temperature_c", "absorption_salinity_psu", "absorption_ph", "absorption_depth_m"},
    SSPModel: {"data", "type", "ranges", "c_matrix", "x", "y", "z", "c"},
    SSPLayer: {"depth", "c", "density", "attenuation"},
    BoundaryCondition: {"type", "depth", "c_p", "c_s", "density", "attenuation_p", "attenuation_s",
                        "grain_size_phi", "rms_roughness_m", "bathymetry", "bathymetry_file",
                        "bathymetry_interpolation", "bathymetry_geoacoustics", "altimetry", "altimetry_file",
                        "altimetry_interpolation", "altimetry_geoacoustics", "reflection_table", "reflection_file",
                        "bathymetry_3d", "altimetry_3d"},
    SourceModel: {"depths", "x", "y", "beam_pattern"},
    ReceiverModel: {"ranges", "depths", "bearings_deg"},
}


@pytest.mark.parametrize("schema", COMMON_FIELDS)
def test_schema_growth_requires_a_new_field_contract(schema):
    assert {f.name for f in fields(schema)} == COMMON_FIELDS[schema]


# Fields whose non-default values are not translated by any common compiler.
INACTIVE_FIELDS = [
    ("environment", "absorption_temperature_c", 25.),
    ("environment", "absorption_salinity_psu", 30.),
    ("environment", "absorption_ph", 7.),
    ("environment", "absorption_depth_m", 100.),
    ("surface", "c_p", 340.), ("surface", "c_s", 0.), ("surface", "density", 1.),
    ("surface", "attenuation_p", .1), ("surface", "attenuation_s", .1),
    ("bottom", "attenuation_s", .1),
]


@pytest.mark.parametrize("model", CONTROL_TYPES)
@pytest.mark.parametrize("target,key,value", INACTIVE_FIELDS)
def test_unconsumed_physics_is_rejected_before_any_model_field(model, target, key, value, monkeypatch):
    scene = deepcopy(ocean_case("pekeris100"))
    owner = scene.environment if target == "environment" else getattr(scene.environment, target)
    setattr(owner, key, value)
    solver = create_forward_model(model)
    def forbidden(*args):
        pytest.fail("Numerical solve ran before input rejection")
    monkeypatch.setattr(solver, "_field", forbidden)
    with pytest.raises(ForwardCapabilityError, match="does not consume"):
        solver.run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("change", ["ranges", "depths", "frequency", "x", "y", "binding", "nan_source"])
def test_single_frequency_bellhop_checks_coordinates_before_simulation(change, monkeypatch):
    from pyacoustics.simulation import Simulation
    scene = deepcopy(ocean_case("pekeris100"))
    if change == "ranges":
        scene.receivers.ranges[0] += 1.
    elif change == "depths":
        scene.receivers.depths[0] += 1.
    elif change == "frequency":
        scene = replace(scene, frequencies_hz=(110.,))
    elif change in {"x", "y"}:
        setattr(scene.source, change, [20.])
    elif change == "binding":
        scene = replace(scene, input_binding="external-replay")
    else:
        scene.source.depths[0] = np.nan
    def forbidden(*args, **kwargs):
        pytest.fail("Simulation ran before input rejection")
    monkeypatch.setattr(Simulation, "__init__", forbidden)
    with pytest.raises((ValueError, ForwardCapabilityError)):
        NativeBellhopForwardModel(BellhopConfig((-20., 20.), num_beams=31)).run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("change", ["density", "water_attenuation", "roughness", "3d", "V", "H", "irregular"])
def test_bellhop_cannot_mislabel_unconsumed_physics_or_components(change, monkeypatch):
    from pyacoustics.simulation import Simulation
    from pyacoustics.schema import Bathymetry3DModel
    scene = deepcopy(ocean_case("pekeris100"))
    controls = BellhopConfig((-20., 20.), num_beams=31)
    if change == "density":
        scene.environment.ssp.data[0].density = 1.05
    elif change == "water_attenuation":
        scene.environment.ssp.data[0].attenuation = .1
        scene.environment.ssp.type = "quad-2d"
    elif change == "roughness":
        scene.environment.bottom.rms_roughness_m = .1
    elif change == "3d":
        scene.environment.bottom.bathymetry_3d = Bathymetry3DModel([0., 100.], [0., 100.], [[200., 200.], [200., 200.]])
    elif change == "irregular":
        controls.receiver_grid = "irregular"
    else:
        controls.beam_type = "cerveny_cartesian"
        controls.cerveny_component = change
    def forbidden(*args, **kwargs):
        pytest.fail("Simulation ran before input rejection")
    monkeypatch.setattr(Simulation, "__init__", forbidden)
    with pytest.raises(ForwardCapabilityError):
        NativeBellhopForwardModel(controls).run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("model", CONTROL_TYPES)
def test_replay_input_cannot_be_reinterpreted_as_a_common_scene(model, monkeypatch):
    scene = replace(ocean_case("pekeris100"), input_binding="external-replay")
    solver = create_forward_model(model)
    def forbidden(*args):
        pytest.fail("Numerical solve ran before input rejection")
    monkeypatch.setattr(solver, "_field", forbidden)
    with pytest.raises(ForwardCapabilityError, match="frozen replay"):
        solver.run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("model", CONTROL_TYPES)
def test_every_common_model_consumes_the_environment_and_source_without_mutating_them(model):
    from pyacoustics.models import scenario_fingerprint
    base = ocean_case("pekeris100")
    scene = replace(base, receivers=ReceiverModel([500., 1000.], [50.]), run_grid=RunGrid((500., 1000.), (50.,)))
    options = {
        "bellhop": {"beams": 101, "step_m": 5.},
        "kraken": {"depth_step_m": 2.},
        "snap": {"depth_step_m": 5., "scan_points": 30},
        "snaprd": {"depth_step_m": 5., "scan_points": 30},
        "prosim": {"depth_step_m": 5., "scan_points": 30},
        "ramgeo": {"depth_step_m": 5., "range_step_m": 50., "pade_terms": 8, "bottom_padding_m": 1000.},
        "oast": {"samples": 8192, "depth_step_m": 10.},
        "orca": {"samples": 8192, "depth_step_m": 10.},
        "gama": {"maximum_bounces": 1,"turning_samples_per_layer":21,"caustic_samples_per_layer":41},
    }
    solver = create_forward_model(model, **options[model])
    fingerprint = scenario_fingerprint(scene)
    baseline = solver.run(scene, ForwardRequest.coherent_field()).pressure
    for change in ("speed", "source"):
        changed = deepcopy(scene)
        if change == "speed":
            for point in changed.environment.ssp.data:
                point.c += 15.
        else:
            changed.source.depths[0] += 10.
        pressure = solver.run(changed, ForwardRequest.coherent_field()).pressure
        assert np.isfinite(pressure).all()
        assert np.linalg.norm(pressure - baseline) / np.linalg.norm(baseline) > 1e-5
    np.testing.assert_array_equal(solver.run(scene, ForwardRequest.coherent_field()).pressure, baseline)
    assert scenario_fingerprint(scene) == fingerprint
