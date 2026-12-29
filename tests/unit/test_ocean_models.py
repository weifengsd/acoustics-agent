"""Physical input rejection, native pressure fidelity, and peer import checks."""
from copy import deepcopy
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardCapabilityError, ForwardRequest, RunGrid
from pyacoustics.models import create_forward_model, scenario_fingerprint
from pyacoustics.schema import ReceiverModel
from pyacoustics.solvers.kraken.field import compute_field


@pytest.mark.parametrize("name", ["snap", "snaprd", "oases", "orca", "gama", "ramgeo", "prosim", "popp", "tpem"])
def test_peer_model_imports(name):
    assert import_module(f"pyacoustics.solvers.{name}")


@pytest.mark.parametrize("name", ["snap", "snaprd", "oast", "oasr", "orca", "gama", "ramgeo", "prosim", "popp", "tpem"])
def test_relocated_examples_parse(name):
    from pathlib import Path
    from pyacoustics.solvers.legacy import load_saga_case
    path = Path(__file__).resolve().parents[2] / "examples/forward_models" / f"{name}.dat"
    case = load_saga_case(name, path)
    assert case.environment is not None
    assert len(case.midpoint_values()) > 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_nonfinite_grid_rejected(value):
    with pytest.raises(ValueError):
        RunGrid((value,), (50.,))


@pytest.mark.parametrize("change", ["density", "absorption", "bathymetry", "grid", "shear"])
def test_unsupported_physics_cannot_be_silently_dropped(change):
    s = deepcopy(ocean_case("pekeris100"))
    if change == "density":
        s.environment.ssp.data[0].density = 1.05
    elif change == "absorption":
        s.environment.absorption_model = "thorp"
    elif change == "bathymetry":
        s.environment.bottom.bathymetry = [(0., 200.), (20000., 210.)]
    elif change == "shear":
        s.environment.bottom.c_s = 700.
    else:
        s.receivers.ranges[0] += 1
    with pytest.raises((ForwardCapabilityError, ValueError)):
        create_forward_model("snap").run(s, ForwardRequest.coherent_field())


def test_unknown_model_options_fail():
    with pytest.raises(TypeError):
        create_forward_model("snap", depth_step=5)
    with pytest.raises(ForwardCapabilityError):
        create_forward_model("tpem")
    with pytest.raises(TypeError):
        create_forward_model("kraken", scan_points=200)


def test_nonfinite_field_is_not_reported_as_a_shape_error(monkeypatch):
    scenario=ocean_case("pekeris100")
    model=create_forward_model("ramgeo")
    monkeypatch.setattr(model,"_field",lambda s:(np.full((len(s.run_grid.depths_m),len(s.run_grid.ranges_m)),np.nan,complex),{}))
    with pytest.raises(FloatingPointError,match="non-finite pressure.*frequency"):
        model.run(scenario,ForwardRequest.coherent_field())


def test_modal_pressure_matches_existing_tl_and_keeps_phase():
    modes = np.array([[0., 1., 0.], [0., .3, .8]])
    roots = np.array([.04 + .00001j, .02 + .00002j])
    args = (modes, roots, np.array([0., 50., 100.]), np.array([500., 900.]), 50., np.array([25., 75.]))
    pressure = compute_field(*args, return_pressure=True)
    np.testing.assert_allclose(-20 * np.log10(abs(pressure)), compute_field(*args))
    assert np.any(pressure.imag != 0)
    with pytest.raises(ValueError, match="Incoherent"):
        compute_field(*args, return_pressure=True, field_option="RA I")


def test_common_snap_axes_input_sensitivity_and_no_mutation():
    s = ocean_case("pekeris100")
    s = replace(s, run_grid=RunGrid((500., 1000.), (50.,)), receivers=ReceiverModel([500., 1000.], [50.]))
    fingerprint = scenario_fingerprint(s)
    model = create_forward_model("snap", depth_step_m=2., scan_points=300)
    a = model.run(s, ForwardRequest.coherent_field())
    altered = deepcopy(s)
    altered.environment.ssp.data[0].c += 15.
    b = model.run(altered, ForwardRequest.coherent_field())
    assert a.pressure.shape == (1, 1, 1, 2)
    np.testing.assert_allclose(-20*np.log10(abs(a.pressure)), a.transmission_loss_db)
    assert scenario_fingerprint(s) == fingerprint
    assert not np.allclose(a.pressure, b.pressure)


def test_oast_gradient_mapping_retains_the_input_and_reports_discretization():
    scenario=ocean_case("munk50")
    fingerprint=scenario_fingerprint(scenario)
    result=create_forward_model("oast").run(scenario,ForwardRequest.coherent_field())
    assert result.pressure.shape==(1,1,3,len(scenario.run_grid.ranges_m))
    assert np.isfinite(result.pressure).all()
    assert result.diagnostics["runs"][0]["ssp_discretization"]=="c-linear midpoint isovelocity cells"
    assert scenario_fingerprint(scenario)==fingerprint


def test_pe_offgrid_receivers_rejected():
    s = ocean_case("pekeris100")
    s = replace(s, run_grid=RunGrid(s.run_grid.ranges_m, (51.,)),
                receivers=ReceiverModel(s.receivers.ranges, [51.]))
    with pytest.raises(ForwardCapabilityError, match="depth grid"):
        create_forward_model("ramgeo").run(s, ForwardRequest.coherent_field())


def test_kraken_trapped_spectrum_matches_isovelocity_mode_count():
    s = ocean_case("pekeris100")
    s = replace(s, run_grid=RunGrid((1000., 2000.), (50.,)), receivers=ReceiverModel([1000., 2000.], [50.]))
    result = create_forward_model("kraken", depth_step_m=.5).run(s, ForwardRequest.coherent_field())
    # Pekeris modes lie below the water/bottom critical angle, not in a
    # mesh-dependent collection covering an unbounded phase-speed interval.
    bound = 2 * s.frequency_hz * 200 * np.sqrt(1/1500**2 - 1/1800**2)
    count = result.diagnostics["runs"][0]["mode_count"]
    assert abs(count - bound) < 1
    assert result.pressure.shape == (1, 1, 1, 2)
