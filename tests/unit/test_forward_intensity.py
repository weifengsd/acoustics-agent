"""Canonical Bellhop C/I/S outputs, axes, failure boundaries and raw power."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import (ForwardCapabilityError, ForwardOutput, ForwardRequest,
                                ForwardScenario, NativeBellhopForwardModel)
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.models import create_forward_model
from pyacoustics.schema import (BellhopConfig, Bellhop3DConfig, BoundaryCondition,
    EnvironmentModel, GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPModel, SSPLayer)
from pyacoustics.simulation import Simulation


def config(dimension=2):
    solver = (BellhopConfig((-20., 20.), num_beams=21, step_size=5.) if dimension == 2
              else Bellhop3DConfig((-20., 20.), (-30., 30.), num_elevation_beams=5,
                                   num_azimuth_beams=5, step_size=5.))
    return SimulationConfig("standard-intensity", 200.,
        EnvironmentModel(SSPModel([SSPLayer(0., 1500.), SSPLayer(200., 1500.)], type="c-linear"),
                         BoundaryCondition("acousto-elastic", depth=200., c_p=1800., density=1.8)),
        GeometryModel(SourceModel([50., 100.]),
                      ReceiverModel([100., 200.], [50., 100.], bearings_deg=[-10., 10.] if dimension == 3 else None)),
        solver)


def request(*outputs):
    return ForwardRequest(frozenset(outputs or (ForwardOutput.INTENSITY, ForwardOutput.TL)))


def adapter(c, mode):
    cls = NativeBellhopForwardModel if c.solver.type == "bellhop" else NativeBellhop3DForwardModel
    return cls.from_simulation_config(c, mode_addition=mode)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
def test_capabilities_follow_the_configured_addition(dimension, mode, monkeypatch):
    c = config(dimension)
    model = adapter(c, mode)
    assert {ForwardOutput.INTENSITY, ForwardOutput.TL}.issubset(model.capabilities)
    assert (ForwardOutput.PRESSURE in model.capabilities) == (mode == "coherent")
    assert (ForwardOutput.TRANSFER_FUNCTION in model.capabilities) == (mode == "coherent")
    if mode != "coherent":
        monkeypatch.setattr(Simulation, "__init__", lambda *a, **k: pytest.fail("solver started before capability check"))
        with pytest.raises(ForwardCapabilityError):
            model.run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("mode", [None, "I", "semi-coherent", 0, []])
def test_invalid_addition_fails_explicitly(dimension, mode):
    with pytest.raises(ValueError, match="mode_addition"):
        adapter(config(dimension), mode)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("mode", ["incoherent", "semicoherent"])
def test_intensity_preserves_raw_power_without_fake_phase(dimension, mode):
    c = config(dimension)
    snapshot = deepcopy(c)
    scene = ForwardScenario.from_simulation_config(c)
    observed = adapter(c, mode).run(scene, request())
    sim = Simulation(c)
    if dimension == 2:
        getattr(sim, f"compute_{mode}_tl")(r_grid=np.array(c.geometry.receivers.ranges),
                                          z_grid=np.array(c.geometry.receivers.depths))
        raw = getattr(sim, f"_{mode}_intensity_cache")[0].transpose(0, 2, 1)
    else:
        sim.compute_coherent_tl_3d_receiver_grid(theta_grid_deg=np.array(c.geometry.receivers.bearings_deg),
            r_grid=np.array(c.geometry.receivers.ranges), z_grid=np.array(c.geometry.receivers.depths), mode_addition=mode)
        raw = getattr(sim, f"_{mode}_pressure_receiver_grid_3d_full")[0].real.transpose(0, 1, 3, 2, 4, 5)[None]
    np.testing.assert_array_equal(observed.intensity, raw)
    assert not np.iscomplexobj(observed.intensity)
    assert observed.pressure is None and observed.transfer_function is None
    np.testing.assert_allclose(observed.transmission_loss_db, -10*np.log10(np.maximum(raw, 1e-30)))
    assert observed.diagnostics["mode_addition"] == mode
    assert observed.diagnostics["phase_convention"] == "not-defined-for-intensity"
    assert observed.provenance["mode_addition"] == mode
    assert c == snapshot


@pytest.mark.parametrize("dimension", [2, 3])
def test_coherent_intensity_is_magnitude_squared_not_an_incoherent_sum(dimension):
    c = config(dimension)
    scene = ForwardScenario.from_simulation_config(c)
    model = adapter(c, "coherent")
    response = model.run(scene, request(ForwardOutput.PRESSURE, ForwardOutput.INTENSITY))
    np.testing.assert_array_equal(response.intensity, abs(response.pressure)**2)
    assert response.transmission_loss_db is None and response.transfer_function is None
    assert response.diagnostics["intensity_definition"] == "coherent-magnitude-squared"
    only = model.run(scene, request(ForwardOutput.INTENSITY))
    np.testing.assert_array_equal(only.intensity, response.intensity)
    assert only.pressure is None


@pytest.mark.parametrize("mode", ["incoherent", "semicoherent"])
def test_two_dimensional_dense_and_batched_power_agree(mode):
    c = config()
    scene = ForwardScenario.from_simulation_config(c)
    dense = adapter(c, mode).run(scene, request())
    c.solver.beam_batch_size = 4
    batched = adapter(c, mode).run(scene, request())
    np.testing.assert_allclose(batched.intensity, dense.intensity, rtol=1e-12, atol=0.)
    assert len(batched.diagnostics["beam_state_plans"]) == 12


@pytest.mark.parametrize("mode", ["incoherent", "semicoherent"])
def test_common_factory_keeps_frequency_and_source_axes(mode):
    c = config()
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    model = create_forward_model("bellhop", beams=21, step_m=5., angle_min_deg=-20., angle_max_deg=20.,
                                 mode_addition=mode, beam_batch_size=4)
    observed = model.run(scene, request())
    assert observed.intensity.shape == (2, 2, 2, 2)
    assert observed.pressure is None and observed.transfer_function is None
    for index, frequency in enumerate(scene.frequency_grid_hz):
        one = replace(scene, frequency_hz=frequency, frequencies_hz=None)
        c.solver.beam_batch_size = 4
        reference = adapter(c, mode).run(one, request())
        np.testing.assert_array_equal(observed.intensity[index], reference.intensity)
    with pytest.raises(ForwardCapabilityError):
        model.run(scene, ForwardRequest.coherent_field())


@pytest.mark.parametrize("mode", ["incoherent", "semicoherent"])
def test_3d_factory_cartesian_sources_and_frequency_independence(mode):
    c = config(3)
    c.geometry.source.x = [-5., 5.]
    c.geometry.source.y = [0., 10.]
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    model = create_forward_model("bellhop3d", elevation_angles=(-20., 20.), azimuth_angles=(-30., 30.),
        num_elevation_beams=5, num_azimuth_beams=5, step_size=5., mode_addition=mode)
    observed = model.run(scene, request())
    assert observed.intensity.shape == (2, 2, 2, 2, 2, 2, 2)
    for fi, frequency in enumerate(scene.frequency_grid_hz):
        for xi, x in enumerate(scene.source.x):
            for yi, y in enumerate(scene.source.y):
                for zi, z in enumerate(scene.source.depths):
                    one = replace(scene, frequency_hz=frequency, frequencies_hz=None, source=SourceModel([z], x=[x], y=[y]))
                    independent = model.run(one, request())
                    np.testing.assert_array_equal(observed.intensity[fi, xi, yi, zi], independent.intensity[0, 0, 0, 0])


@pytest.mark.parametrize("mode", ["incoherent", "semicoherent"])
def test_3d_repeated_and_unsorted_receiver_axes_remain_literal(mode):
    c = config(3)
    c.geometry.receivers.ranges = [200., 100., 200.]
    c.geometry.receivers.depths = [100., 50., 100.]
    c.geometry.receivers.bearings_deg = [10., -10., 10.]
    observed = adapter(c, mode).run(ForwardScenario.from_simulation_config(c), request())
    for axis in [-1, -2, -3]:
        np.testing.assert_array_equal(np.take(observed.intensity, 0, axis=axis), np.take(observed.intensity, 2, axis=axis))


@pytest.mark.parametrize("dimension", [2, 3])
def test_semicoherent_zero_source_remains_zero_not_a_display_floor(dimension):
    c = config(dimension)
    c.geometry.source.depths = [0.]
    observed = adapter(c, "semicoherent").run(ForwardScenario.from_simulation_config(c), request())
    assert np.all(observed.intensity == 0.)
    assert np.all(observed.transmission_loss_db == 300.)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("bad", [-1., np.inf, 1j])
def test_corrupted_raw_power_fails_even_for_tl_only(dimension, bad, monkeypatch):
    c = config(dimension)
    if dimension == 2:
        def fake(sim, **kwargs):
            sim._incoherent_intensity_cache = (np.full((2, 2, 2), bad), None, None)
            sim._intensity_ray_state_plan_cache = []
        monkeypatch.setattr(Simulation, "compute_incoherent_tl", fake)
    else:
        def fake(sim, **kwargs):
            sim._incoherent_pressure_receiver_grid_3d_full = (np.full((1, 1, 2, 2, 2, 2), bad, dtype=complex), None, None, None)
        monkeypatch.setattr(Simulation, "compute_coherent_tl_3d_receiver_grid", fake)
    with pytest.raises(FloatingPointError):
        adapter(c, "incoherent").run(ForwardScenario.from_simulation_config(c), request(ForwardOutput.TL))


@pytest.mark.parametrize("dimension", [2, 3])
def test_late_frequency_failure_does_not_publish_partial_results(dimension, monkeypatch):
    c = config(dimension)
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    method = "compute_incoherent_tl" if dimension == 2 else "compute_coherent_tl_3d_receiver_grid"
    original = getattr(Simulation, method)
    def late_failure(sim, **kwargs):
        if sim.config.frequency == 300.:
            raise RuntimeError("late frequency failure")
        return original(sim, **kwargs)
    monkeypatch.setattr(Simulation, method, late_failure)
    model = (create_forward_model("bellhop", beams=21, step_m=5., angle_min_deg=-20., angle_max_deg=20., mode_addition="incoherent")
             if dimension == 2 else adapter(c, "incoherent"))
    with pytest.raises(RuntimeError, match="late frequency failure"):
        model.run(scene, request())


@pytest.mark.parametrize("beam,mode", [("simple_gaussian", "incoherent"), ("simple_gaussian", "semicoherent"),
    ("geometric_gaussian_ray_centered", "coherent"), ("geometric_gaussian_ray_centered", "incoherent"),
    ("geometric_gaussian_ray_centered", "semicoherent")])
def test_unimplemented_beam_modes_never_substitute_a_cartesian_algorithm(beam, mode, monkeypatch):
    from pyacoustics.solvers.bellhop.core import PyBellhop
    c = config()
    c.solver.beam_type = beam
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", lambda *a, **k: pytest.fail("unsupported beam was traced"))
    with pytest.raises(ForwardCapabilityError, match="fallback"):
        adapter(c, mode)
    compute = {"coherent":"compute_coherent_tl", "incoherent":"compute_incoherent_tl", "semicoherent":"compute_semicoherent_tl"}[mode]
    with pytest.raises(NotImplementedError, match="fallback"):
        getattr(Simulation(c), compute)()


def test_ray_centered_hat_linear_power_uses_one_window_weight():
    from pyacoustics.solvers.bellhop.beam import compute_geometric_hat_ray_centered_field
    r = np.array([[0., 50., 100.]])
    z = np.full_like(r, 50.)
    c = np.full_like(r, 1500.)
    args = (np.array([100.]), np.array([50., 75.]), r, z, c, (r/1500.).astype(complex),
            r*1500., np.full(r.shape, 1j), np.array([3]), np.array([0.]), 1., 1500., 1.,
            np.full_like(r, 1./1500.), np.zeros_like(r))
    pressure = compute_geometric_hat_ray_centered_field(*args)
    power = compute_geometric_hat_ray_centered_field(*args, coherent=False)
    np.testing.assert_allclose(power.real, [[1e-4, .75e-4]], rtol=1e-12)
    np.testing.assert_allclose(abs(pressure)**2, [[1e-4, .75**2*1e-4]], rtol=1e-12)
    expected = -1j*.01*np.exp(-1j*2*np.pi*100/1500.)
    np.testing.assert_allclose(pressure[0, 0], expected, rtol=1e-12)
    assert np.all(power.imag == 0.)


@pytest.mark.parametrize("mode,run_type", [("coherent", "C"), ("incoherent", "I"), ("semicoherent", "S")])
def test_ray_centered_hat_parity_entry_uses_the_same_projected_kernel(mode, run_type):
    from pyacoustics.solvers.bellhop.tl_parity import compute_native_tl_grid
    c = config()
    c.solver.beam_type = "geometric_hat_ray_centered"
    sim = Simulation(c)
    compute = getattr(sim, f"compute_{mode}_tl")
    grids = {"r_grid":np.array(c.geometry.receivers.ranges), "z_grid":np.array(c.geometry.receivers.depths)}
    np.testing.assert_array_equal(compute(**grids), compute_native_tl_grid(c, grids["r_grid"], grids["z_grid"], run_type=run_type))


def test_simple_gaussian_canonical_path_consumes_raw_sgb_pressure(monkeypatch):
    import pyacoustics.solvers.bellhop.beam as beam
    c = config()
    c.solver.beam_type = "simple_gaussian"
    monkeypatch.setattr(beam, "compute_pressure_field_coherent", lambda *a, **k: pytest.fail("SGB silently used Gaussian Cartesian"))
    response = adapter(c, "coherent").run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
    assert response.pressure.shape == (2, 2, 2) and np.linalg.norm(response.pressure) > 0.
