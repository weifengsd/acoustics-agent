"""Canonical arrivals: physical scaling, complete axes, admission and corruption."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import ForwardCapabilityError, ForwardOutput, ForwardRequest, ForwardScenario, NativeBellhopForwardModel, RunGrid
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.forward_arrivals import ArrivalControls, ArrivalGrid, ArrivalPaths, AXES_2D, AXES_3D
from pyacoustics.models import create_forward_model
from pyacoustics.schema import BellhopConfig, BoundaryCondition, SourceModel, ReceiverModel
from tests.unit.test_forward3d import small_config


REQUEST = ForwardRequest(frozenset({ForwardOutput.ARRIVALS}))


def config_2d():
    c = small_config()
    c.geometry.receivers.bearings_deg = None
    c.geometry.receivers.depths = [100.]
    c.environment.ssp.type = "c-linear"
    c.solver = BellhopConfig((-10., 10.), num_beams=5, step_size=5., beam_type="geometric_hat")
    return c


def assert_paths_equal(actual, expected):
    for name in ArrivalPaths.__dataclass_fields__:
        if getattr(actual, name) is None:
            assert getattr(expected, name) is None
        else:
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_2d_direct_arrival_scaling_time_phase_and_empty_cell():
    c = config_2d()
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), REQUEST)
    assert result.pressure is None and result.transmission_loss_db is None
    assert result.arrivals.axes == AXES_2D
    for i, distance in enumerate(c.geometry.receivers.ranges):
        record = result.arrivals.records[0, 0, 0, i]
        assert record.count == 1
        np.testing.assert_allclose(record.delays_s, [distance / 1500.], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(record.amplitudes, [1. / distance], rtol=1e-12)
        np.testing.assert_array_equal(record.top_bounces, [0])
        np.testing.assert_array_equal(record.bottom_bounces, [0])
    c.geometry.receivers.depths = [10.]
    c.geometry.receivers.ranges = [25.]
    empty = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), REQUEST)
    assert empty.arrivals.records[0, 0, 0, 0].count == 0
    empty.validate(REQUEST)


def test_mixed_strided_boundary_profiles_compile_for_canonical_fields_and_arrivals():
    # The lower profile parser creates strided radius columns. A unit test
    # with flat boundaries alone cannot exercise this Numba specialization.
    c = config_2d()
    c.environment.bottom.bathymetry = [(0., 200.), (300., 190.)]
    c.environment.surface.altimetry = [(0., 0.), (300., 1.)]
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),
        ForwardRequest(ForwardRequest.coherent_field().outputs | {ForwardOutput.ARRIVALS}))
    assert np.isfinite(result.pressure).all()
    assert result.arrivals.counts.sum() > 0
    result.validate()


def test_2d_matches_raw_coefficients_and_combined_fields_without_roundtrip():
    from pyacoustics.solvers.bellhop.arrivals import compute_arrival_grid
    c = config_2d()
    c.geometry.source.depths = [80., 100.]
    c.geometry.receivers.depths = [80., 100.]
    c.geometry.receivers.ranges = [200., 100., 200.]
    request = ForwardRequest(ForwardRequest.coherent_field().outputs | {ForwardOutput.ARRIVALS})
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), request)
    raw = compute_arrival_grid(c)
    for source, depth, distance in np.ndindex(raw.arrivals.transpose(2, 1, 0).shape):
        expected = raw.arrivals[distance, depth, source]
        actual = result.arrivals.records[0, source, depth, distance]
        np.testing.assert_array_equal(actual.delays_s, [a.delay for a in expected])
        np.testing.assert_allclose(actual.amplitudes, [a.complex_amplitude / np.sqrt(c.geometry.receivers.ranges[distance]) for a in expected], rtol=1e-15)
    fields = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
    np.testing.assert_array_equal(result.pressure, fields.pressure)
    assert_paths_equal(result.arrivals.records[0, 0, 0, 0], result.arrivals.records[0, 0, 0, 2])


def test_factory_2d_multifrequency_multisource_matches_independent_runs():
    c = config_2d()
    c.environment.bottom = BoundaryCondition("acousto-elastic", depth=200., c_p=1800., density=2., c_s=0.)
    c.geometry.source.depths = [80., 100.]
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    model = create_forward_model("bellhop", beams=5, step_m=5., angle_min_deg=-10., angle_max_deg=10.)
    result = model.run(scene, REQUEST)
    assert result.arrivals.records.shape == (2, 2, 1, 2)
    for fi, frequency in enumerate(scene.frequency_grid_hz):
        for si, depth in enumerate(scene.source.depths):
            one = replace(scene, frequency_hz=frequency, frequencies_hz=None, source=SourceModel([depth]))
            independent = model.run(one, REQUEST)
            for ri in range(2):
                assert_paths_equal(result.arrivals.records[fi, si, 0, ri], independent.arrivals.records[0, 0, 0, ri])
    combined = model.run(scene, ForwardRequest(ForwardRequest.coherent_field().outputs | {ForwardOutput.ARRIVALS}))
    for index in np.ndindex(result.arrivals.records.shape):
        assert_paths_equal(result.arrivals.records[index], combined.arrivals.records[index])


def test_3d_all_frequency_source_receiver_axes_and_numpy_sources():
    c = small_config()
    c.geometry.source.x = np.array([-5., 5.])
    c.geometry.source.y = np.array([0., 10.])
    c.geometry.source.depths = [80., 100.]
    c.geometry.receivers.ranges = [200., 100., 200.]
    c.solver.num_elevation_beams = c.solver.num_azimuth_beams = 3
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    model = NativeBellhop3DForwardModel(c.solver)
    result = model.run(scene, REQUEST)
    assert result.arrivals.axes == AXES_3D
    assert result.arrivals.records.shape == (2, 2, 2, 2, 2, 2, 3)
    for fi, frequency in enumerate(scene.frequency_grid_hz):
        for ix, x in enumerate(scene.source.x):
            for iy, y in enumerate(scene.source.y):
                for iz, depth in enumerate(scene.source.depths):
                    one = replace(scene, frequency_hz=frequency, frequencies_hz=None, source=SourceModel([depth], x=[x], y=[y]))
                    independent = model.run(one, REQUEST)
                    for index in np.ndindex(2, 2, 3):
                        assert_paths_equal(result.arrivals.records[(fi, ix, iy, iz) + index], independent.arrivals.records[(0, 0, 0, 0) + index])
    # Request duplicates and order are identities, not a deduplicated grid.
    assert_paths_equal(result.arrivals.records[0, 0, 0, 0, 0, 0, 0], result.arrivals.records[0, 0, 0, 0, 0, 0, 2])
    np.testing.assert_array_equal(scene.source.x, c.geometry.source.x)


def test_3d_combined_incoherent_field_and_arrivals_are_independent():
    c = small_config()
    c.solver.num_elevation_beams = c.solver.num_azimuth_beams = 3
    scene = ForwardScenario.from_simulation_config(c)
    model = NativeBellhop3DForwardModel(c.solver, mode_addition="incoherent")
    request = ForwardRequest(frozenset({ForwardOutput.INTENSITY, ForwardOutput.ARRIVALS}))
    together = model.run(scene, request)
    separate = model.run(scene, REQUEST)
    power = model.run(scene, ForwardRequest(frozenset({ForwardOutput.INTENSITY})))
    np.testing.assert_array_equal(together.intensity, power.intensity)
    assert together.pressure is None
    for index in np.ndindex(separate.arrivals.records.shape):
        assert_paths_equal(together.arrivals.records[index], separate.arrivals.records[index])


def test_3d_central_direct_path_has_independent_analytic_time_and_amplitude():
    c = small_config()
    c.solver.elevation_angles = (-20., 20.)
    c.solver.azimuth_angles = (-30., 30.)
    c.solver.num_elevation_beams = c.solver.num_azimuth_beams = 3
    c.geometry.receivers = ReceiverModel([100., 200.], [100.], bearings_deg=[0.])
    result = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), REQUEST)
    for i, distance in enumerate(c.geometry.receivers.ranges):
        record = result.arrivals.records[0, 0, 0, 0, 0, 0, i]
        central = (abs(record.source_declination_deg) < 1e-12) & (abs(record.source_azimuth_deg) < 1e-12)
        assert np.count_nonzero(central) == 1
        np.testing.assert_allclose(record.delays_s[central], [distance / 1500.], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(record.amplitudes[central], [1. / (2. * np.pi * distance)], rtol=1e-12)


def test_3d_receiver_permutation_does_not_change_arrival_ownership():
    c = small_config()
    c.solver.num_elevation_beams = c.solver.num_azimuth_beams = 3
    scene = ForwardScenario.from_simulation_config(c)
    model = NativeBellhop3DForwardModel(c.solver)
    before = model.run(scene, REQUEST).arrivals.records
    receiver = ReceiverModel([200., 100., 200.], [100., 50.], bearings_deg=[10., -10.])
    permuted = replace(scene, receivers=receiver, run_grid=RunGrid((200., 100., 200.), (100., 50.), (10., -10.)))
    after = model.run(permuted, REQUEST).arrivals.records
    for bearing, depth, distance in np.ndindex(2, 2, 3):
        assert_paths_equal(after[0, 0, 0, 0, bearing, depth, distance],
                           before[0, 0, 0, 0, 1 - bearing, 1 - depth, (1, 0, 1)[distance]])


@pytest.mark.parametrize("mode", ["coherent", "incoherent", "semicoherent"])
def test_2d_field_axis_restoration_with_repeated_and_reversed_requests(mode):
    c = config_2d()
    c.geometry.receivers.depths = [80., 100.]
    scene = ForwardScenario.from_simulation_config(c)
    model = NativeBellhopForwardModel(c.solver, mode_addition=mode)
    output = ForwardOutput.PRESSURE if mode == "coherent" else ForwardOutput.INTENSITY
    request = ForwardRequest(frozenset({output, ForwardOutput.ARRIVALS}))
    before = model.run(scene, request)
    receiver = ReceiverModel([200., 100., 200.], [100., 80., 100.])
    permuted = replace(scene, receivers=receiver, run_grid=RunGrid((200., 100., 200.), (100., 80., 100.)))
    after = model.run(permuted, request)
    field = "pressure" if mode == "coherent" else "intensity"
    expected = getattr(before, field)[:, [1, 0, 1], :][:, :, [1, 0, 1]]
    np.testing.assert_array_equal(getattr(after, field), expected)
    assert after.diagnostics["field_execution_receiver_grid"]["range_indices"] == [1, 0, 1]


@pytest.mark.parametrize("changed", ["real-amplitudes", "wrong-length", "negative-bounces"])
def test_arrival_record_corruption_cannot_infer_phase_or_relabel_paths(changed):
    c = config_2d()
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), REQUEST)
    record = result.arrivals.records[0, 0, 0, 0]
    kwargs = {"amplitudes": record.amplitudes.real} if changed == "real-amplitudes" else (
        {"delays_s": np.zeros(2, complex)} if changed == "wrong-length" else {"top_bounces": np.array([-1])})
    result.arrivals.records[0, 0, 0, 0] = replace(record, **kwargs)
    with pytest.raises((TypeError, ValueError)):
        result.validate(REQUEST)


@pytest.mark.parametrize("controls", [{"max_arrivals": 0}, {"max_arrivals": 1.5}, {"max_arrivals": True},
    {"max_output_mib": np.nan}, {"max_output_mib": False}])
def test_invalid_arrival_controls(controls):
    with pytest.raises(ValueError):
        ArrivalControls(**controls)


@pytest.mark.parametrize("three_d", [False, True])
def test_arrival_output_admission_precedes_all_numerics(three_d, monkeypatch):
    from pyacoustics.solvers.bellhop.core import PyBellhop
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    def forbidden(*args, **kwargs):
        pytest.fail("Numerics started before arrival output admission")
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", forbidden)
    monkeypatch.setattr(PyBellhop3D, "run_ray_tracing", forbidden)
    c = small_config() if three_d else config_2d()
    cls = NativeBellhop3DForwardModel if three_d else NativeBellhopForwardModel
    model = cls(c.solver, arrival_controls=ArrivalControls(max_output_mib=1e-6))
    with pytest.raises(MemoryError, match="arrivals"):
        model.run(ForwardScenario.from_simulation_config(c), ForwardRequest(ForwardRequest.coherent_field().outputs | {ForwardOutput.ARRIVALS}))


def test_common_factory_budget_precedes_field_computation(monkeypatch):
    from pyacoustics.models import OceanForwardModel
    c = config_2d()
    c.environment.bottom = BoundaryCondition("acousto-elastic", depth=200., c_p=1800., density=2., c_s=0.)
    model = create_forward_model("bellhop", arrival_controls=ArrivalControls(max_output_mib=1e-6))
    monkeypatch.setattr(OceanForwardModel, "_field", lambda *args: pytest.fail("field started before admission"))
    with pytest.raises(MemoryError, match="arrivals"):
        model.run(ForwardScenario.from_simulation_config(c), ForwardRequest(ForwardRequest.coherent_field().outputs | {ForwardOutput.ARRIVALS}))


@pytest.mark.parametrize("key,value", [("beam_type", "cerveny_cartesian"), ("source_type", "line"),
                                      ("receiver_grid", "irregular"), ("beam_batch_size", 2)])
def test_unsupported_arrival_controls_rejected_before_trace(key, value, monkeypatch):
    from pyacoustics.solvers.bellhop.core import PyBellhop
    c = config_2d()
    setattr(c.solver, key, value)
    model = NativeBellhopForwardModel(c.solver)
    assert ForwardOutput.ARRIVALS not in model.capabilities
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", lambda *args, **kwargs: pytest.fail("unsupported controls traced"))
    with pytest.raises(ForwardCapabilityError, match="arrivals"):
        model.run(ForwardScenario.from_simulation_config(c), REQUEST)


def test_saturated_cells_and_controls_remain_visible():
    c = config_2d()
    controls = ArrivalControls(max_arrivals=np.int64(1))
    result = NativeBellhopForwardModel(c.solver, arrival_controls=controls).run(ForwardScenario.from_simulation_config(c), REQUEST)
    assert result.diagnostics["arrival_possibly_truncated_cells"] == [[0, 0, 0, 0], [0, 0, 0, 1]]
    assert result.provenance["arrival_controls"]["max_arrivals"] == 1


def test_mutated_arrival_coordinates_and_nonfinite_paths_revalidated():
    c = config_2d()
    result = NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), REQUEST)
    result.arrivals.coordinates["range"][0] += 1
    with pytest.raises(ValueError, match="coordinates differ"):
        result.validate(REQUEST)
    result.arrivals.coordinates["range"][0] -= 1
    result.arrivals.records[0, 0, 0, 0].delays_s[0] = np.nan + 1j
    with pytest.raises(ValueError, match="delays_s"):
        result.validate(REQUEST)


def test_raw_backend_coordinate_mismatch_is_not_relabelled(monkeypatch):
    import pyacoustics.solvers.bellhop.arrivals as backend
    real = backend.compute_arrival_grid
    def corrupt(*args, **kwargs):
        raw = real(*args, **kwargs)
        raw.receiver_ranges = raw.receiver_ranges + 1.
        return raw
    monkeypatch.setattr(backend, "compute_arrival_grid", corrupt)
    c = config_2d()
    with pytest.raises(ValueError, match="execution coordinates"):
        NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), REQUEST)


def test_failed_later_frequency_does_not_poison_reused_model(monkeypatch):
    import pyacoustics.forward_arrivals as adapter
    real = adapter.compute_arrival_slice
    c = small_config()
    c.solver.num_elevation_beams = c.solver.num_azimuth_beams = 3
    scene = replace(ForwardScenario.from_simulation_config(c), frequencies_hz=(200., 300.))
    model = NativeBellhop3DForwardModel(c.solver)
    def fail_late(config, controls):
        if config.frequency == 300.:
            raise RuntimeError("late arrival failure")
        return real(config, controls)
    monkeypatch.setattr(adapter, "compute_arrival_slice", fail_late)
    with pytest.raises(RuntimeError, match="late arrival failure"):
        model.run(scene, REQUEST)
    single = replace(scene, frequencies_hz=None)
    expected = NativeBellhop3DForwardModel(c.solver).run(single, REQUEST)
    recovered = model.run(single, REQUEST)
    for index in np.ndindex(expected.arrivals.records.shape):
        assert_paths_equal(recovered.arrivals.records[index], expected.arrivals.records[index])
