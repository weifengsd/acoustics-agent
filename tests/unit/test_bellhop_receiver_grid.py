"""The requested receiver axes determine tracing, sampling and cached labels."""
from copy import deepcopy

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.core import PyBellhop


METHODS = ["compute_coherent_tl", "compute_incoherent_tl", "compute_semicoherent_tl"]


def small_config(beam="geometric_gaussian"):
    config = water_config(loss=0., beam=beam, step_m=2.)
    config.frequency = 200.
    config.geometry.receivers.ranges = [100., 200.]
    config.geometry.receivers.depths = [50., 100., 150.]
    config.solver.angles = (-20., 20.)
    config.solver.num_beams = 0
    return config


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("beam", ["geometric_gaussian", "geometric_hat", "cerveny_cartesian", "cerveny_ray_centered"])
def test_custom_grid_matches_the_same_grid_in_configuration(method, beam):
    config = small_config(beam)
    before = deepcopy(config)
    ranges = np.asarray([300., 700., 1000.])
    depths = np.asarray([50., 100., 150.])
    simulation = Simulation(config)
    actual = getattr(simulation, method)(r_grid=ranges, z_grid=depths)
    aligned = deepcopy(config)
    aligned.geometry.receivers.ranges = ranges.tolist()
    aligned.geometry.receivers.depths = depths.tolist()
    reference_simulation = Simulation(aligned)
    expected = getattr(reference_simulation, method)(r_grid=ranges, z_grid=depths)
    np.testing.assert_array_equal(actual, expected)
    if method == "compute_coherent_tl":
        np.testing.assert_array_equal(simulation._coherent_pressure_cache[0], reference_simulation._coherent_pressure_cache[0])
    assert config == before


@pytest.mark.parametrize("method,cache", [(METHODS[0], "_coherent_tl_cache"),
                                          (METHODS[1], "_incoherent_tl_cache"),
                                          (METHODS[2], "_semicoherent_tl_cache")])
def test_cached_receiver_coordinates_do_not_alias_caller_arrays(method, cache):
    config = small_config()
    ranges = np.asarray(config.geometry.receivers.ranges)
    depths = np.asarray(config.geometry.receivers.depths)
    original_ranges = ranges.copy()
    original_depths = depths.copy()
    simulation = Simulation(config)
    getattr(simulation, method)(r_grid=ranges, z_grid=depths)
    ranges[:] = -1.
    depths[:] = -1.
    np.testing.assert_array_equal(getattr(simulation, cache)[1], original_ranges)
    np.testing.assert_array_equal(getattr(simulation, cache)[2], original_depths)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("axis", [[], [200., 100.], [100., 100.], [np.nan], [np.inf], [[100., 200.]], [-1., 100.], [0.]])
def test_invalid_receiver_range_fails_before_tracing(monkeypatch, method, axis):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid receiver grid reached ray tracing")
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", forbidden)
    with pytest.raises(ValueError, match="r_grid"):
        getattr(Simulation(small_config()), method)(r_grid=axis, z_grid=[100.])


@pytest.mark.parametrize("axis", [[], [150., 100.], [100., 100.], [np.nan], [np.inf], [[100., 150.]]])
def test_invalid_receiver_depth_fails_before_tracing(monkeypatch, axis):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid receiver grid reached ray tracing")
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", forbidden)
    with pytest.raises(ValueError, match="z_grid"):
        Simulation(small_config()).compute_coherent_tl(r_grid=[100.], z_grid=axis)


@pytest.mark.parametrize("method", METHODS)
def test_short_range_default_axis_stays_inside_the_requested_range(method):
    config = small_config()
    config.geometry.receivers.ranges = [50.]
    simulation = Simulation(config)
    actual = getattr(simulation, method)(num_r=5, z_grid=[100.])
    assert actual.shape == (5, 1)
    cache = (simulation._coherent_tl_cache if method == METHODS[0] else
             simulation._incoherent_tl_cache if method == METHODS[1] else simulation._semicoherent_tl_cache)
    assert np.all(np.diff(cache[1]) > 0)
    assert 0 < cache[1][0] < cache[1][-1] == 50.


@pytest.mark.parametrize("method", METHODS)
def test_custom_grid_can_shorten_the_trace_and_change_auto_selection(method):
    config = small_config()
    config.geometry.receivers.ranges = [100., 1000.]
    simulation = Simulation(config)
    ranges = np.asarray([50., 100.])
    depths = np.asarray([100.])
    getattr(simulation, method)(r_grid=ranges, z_grid=depths)
    plans = (simulation._coherent_ray_state_plan_cache if method == METHODS[0]
             else simulation._intensity_ray_state_plan_cache)
    count = 2 + int(np.radians(40.) / np.sqrt(1500. / (6. * config.frequency * 100.)))
    assert plans[0]["beams"] == count
    assert config.solver.num_beams == 0


@pytest.mark.parametrize("method", METHODS)
def test_requested_range_drives_the_budget_before_ray_tracing(monkeypatch, method):
    from pyacoustics.solvers.bellhop import core
    from pyacoustics.solvers.bellhop.resources import BeamStateBudgetError
    config = small_config()
    config.solver.num_beams = 1001
    config.solver.step_size = .1
    def forbidden(*args, **kwargs):
        pytest.fail("Oversized runtime grid reached numerical tracing")
    monkeypatch.setattr(core, "trace_beam_ray", forbidden)
    simulation = Simulation(config)
    with pytest.raises(BeamStateBudgetError) as error:
        getattr(simulation, method)(r_grid=[100000.], z_grid=[100.])
    assert error.value.plan["estimated_mib"] > 4096.
    assert config.geometry.receivers.ranges == [100., 200.]


@pytest.mark.parametrize("method,cache", [(METHODS[0], "_coherent_tl_cache"),
                                          (METHODS[1], "_incoherent_tl_cache"),
                                          (METHODS[2], "_semicoherent_tl_cache")])
def test_bad_grid_recompute_clears_the_previous_output(method, cache):
    simulation = Simulation(small_config())
    getattr(simulation, method)(r_grid=[100., 200.], z_grid=[100.])
    assert getattr(simulation, cache) is not None
    with pytest.raises(ValueError, match="r_grid"):
        getattr(simulation, method)(r_grid=[200., 100.], z_grid=[100.])
    assert getattr(simulation, cache) is None
    if method == METHODS[0]:
        assert simulation._coherent_pressure_cache is None


@pytest.mark.parametrize("name", ["num_r", "num_z"])
@pytest.mark.parametrize("value", [0, -1, True, 2.5, np.nan])
def test_invalid_default_sample_count_has_a_named_error(name, value):
    with pytest.raises(ValueError, match=name):
        Simulation(small_config()).compute_coherent_tl(**{name: value})


def test_explicit_lists_can_override_an_empty_configured_range():
    config = small_config()
    config.geometry.receivers.ranges = []
    actual = Simulation(config).compute_coherent_tl(r_grid=[100., 200.], z_grid=[100.])
    assert actual.shape == (2, 1)
    assert config.geometry.receivers.ranges == []


def test_complex_coordinates_are_not_silently_cast_to_real():
    with pytest.raises(ValueError, match="real coordinates"):
        Simulation(small_config()).compute_coherent_tl(r_grid=[100.+1.j], z_grid=[100.])


def test_custom_grid_plot_and_shd_export_use_actual_axes(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from pyacoustics.solvers.external_io import read_at_shd_full
    ranges = np.asarray([300., 650., 1000.])
    depths = np.asarray([50., 85., 150.])
    original = Axes.pcolormesh
    captured = []
    def checked(self, *args, **kwargs):
        if len(args) == 3 and np.shape(args[2]) == (3, 3):
            captured.append((np.asarray(args[0]).copy(), np.asarray(args[1]).copy()))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Axes, "pcolormesh", checked)
    simulation = Simulation(small_config())
    simulation.compute_coherent_tl(r_grid=ranges, z_grid=depths,
                                   save_path=str(tmp_path / "field.png"),
                                   save_shd_path=str(tmp_path / "field.shd"))
    assert (tmp_path / "field.png").stat().st_size > 1000
    assert len(captured) == 1
    np.testing.assert_array_equal(captured[0][0], ranges / 1000.)
    np.testing.assert_array_equal(captured[0][1], depths)
    shade = read_at_shd_full(tmp_path / "field.shd")
    np.testing.assert_array_equal(shade.receiver_ranges_m, ranges)
    np.testing.assert_array_equal(shade.receiver_depths_m, depths)
    np.testing.assert_allclose(shade.pressure[0, 0].T, simulation._coherent_pressure_cache[0], rtol=1e-7)
    assert not plt.get_fignums()


def test_failed_recompute_has_a_named_query_error():
    simulation = Simulation(small_config())
    simulation.compute_coherent_tl(r_grid=[100., 200.], z_grid=[100.])
    with pytest.raises(ValueError, match="r_grid"):
        simulation.compute_coherent_tl(r_grid=[200., 100.], z_grid=[100.])
    with pytest.raises(RuntimeError, match="has not been computed"):
        simulation.get_coherent_tl(100., 100.)


def test_multisource_coherent_query_requires_an_explicit_source():
    config = small_config()
    config.geometry.source.depths = [50., 100.]
    simulation = Simulation(config)
    tl = simulation.compute_coherent_tl(r_grid=[300., 700.], z_grid=[50., 100.])
    with pytest.raises(ValueError, match="explicit source_index"):
        simulation.get_coherent_tl(700., 100.)
    for index in range(2):
        assert simulation.get_coherent_tl(700., 100., source_index=index) == tl[index, 1, 1]
    for index in [-1, 2, True, .5]:
        with pytest.raises(ValueError, match="source_index"):
            simulation.get_coherent_tl(700., 100., source_index=index)


@pytest.mark.parametrize("range_m,depth_m", [(np.nan, 100.), (100., np.inf), (None, 100.),
                                          (np.complex128(100.+1.j), 100.), (100., 100.+1.j)])
def test_coherent_query_rejects_nonfinite_coordinates(range_m, depth_m):
    simulation = Simulation(small_config())
    simulation.compute_coherent_tl(r_grid=[100., 200.], z_grid=[100.])
    with pytest.raises(ValueError, match="finite real"):
        simulation.get_coherent_tl(range_m, depth_m)
