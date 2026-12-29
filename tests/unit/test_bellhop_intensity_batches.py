"""Intensity batching sums power, never TL or displayed zero-field values."""
from copy import deepcopy
import weakref

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.bellhop.tl_parity import compute_native_tl_grid


def config_for(beam="geometric_gaussian"):
    config = water_config(beam=beam, loss=.001, step_m=2.)
    config.frequency = 200.
    config.geometry.receivers.ranges = [100., 250.]
    config.geometry.receivers.depths = [50., 100., 150.]
    config.solver.angles = (-20., 20.)
    config.solver.num_beams = 21
    return config


@pytest.mark.parametrize("beam", ["cerveny_cartesian", "cerveny_ray_centered"])
def test_cerveny_s_consumes_the_zero_depth_source_factor(beam):
    config = config_for(beam)
    config.geometry.source.depths = [0.]
    simulation = Simulation(config)
    r = np.asarray(config.geometry.receivers.ranges)
    z = np.asarray(config.geometry.receivers.depths)
    intensity_tl = simulation.compute_incoherent_tl(r_grid=r, z_grid=z)
    assert np.any(intensity_tl < 120.)
    np.testing.assert_array_equal(simulation.compute_semicoherent_tl(r_grid=r, z_grid=z), np.full((2, 3), 120.))
    np.testing.assert_array_equal(compute_native_tl_grid(config, r, z, run_type="S"), np.full((2, 3), 120.))


@pytest.mark.parametrize("method,cache", [("compute_incoherent_tl", "_incoherent_intensity_cache"),
                                          ("compute_semicoherent_tl", "_semicoherent_intensity_cache")])
@pytest.mark.parametrize("beam", ["geometric_hat", "geometric_gaussian", "cerveny_cartesian", "cerveny_ray_centered"])
@pytest.mark.parametrize("source_type", ["point", "line"])
def test_batched_power_matches_dense(method, cache, beam, source_type):
    config = config_for(beam)
    config.solver.source_type = source_type
    config.geometry.source.depths = [50., 100.]
    original = deepcopy(config)
    dense = Simulation(config)
    dense_tl = getattr(dense, method)(r_grid=[100., 250.], z_grid=[50., 100., 150.])
    for size in [1, 8, 50]:
        batched = Simulation(config)
        tl = getattr(batched, method)(r_grid=[100., 250.], z_grid=[50., 100., 150.], beam_batch_size=size)
        np.testing.assert_allclose(getattr(batched, cache)[0], getattr(dense, cache)[0], rtol=1e-12, atol=1e-20)
        np.testing.assert_allclose(tl, dense_tl, rtol=1e-12, atol=1e-10)
    assert config == original


@pytest.mark.parametrize("beam", ["geometric_hat", "geometric_gaussian", "cerveny_cartesian", "cerveny_ray_centered"])
def test_empty_s_batches_do_not_create_power_from_the_120db_display(beam):
    config = config_for(beam)
    config.geometry.source.depths = [0.]
    simulation = Simulation(config)
    tl = simulation.compute_semicoherent_tl(r_grid=[100., 250.], z_grid=[50., 100., 150.], beam_batch_size=1)
    np.testing.assert_array_equal(simulation._semicoherent_intensity_cache[0], np.zeros((2, 3)))
    np.testing.assert_array_equal(tl, np.full((2, 3), 120.))


@pytest.mark.parametrize("method,cache", [("compute_incoherent_tl", "_incoherent_intensity_cache"),
                                          ("compute_semicoherent_tl", "_semicoherent_intensity_cache")])
def test_late_failure_does_not_publish_partial_power(monkeypatch, method, cache):
    simulation = Simulation(config_for())
    getattr(simulation, method)(r_grid=[100., 250.], z_grid=[100.])
    original = PyBellhop.run_beam_tracing
    calls = 0
    refs = []
    def fail(self, *args, **kwargs):
        nonlocal calls
        if refs:
            assert refs[-1]() is None
        calls += 1
        if calls == 3:
            raise RuntimeError("Late power batch failure")
        state = original(self, *args, **kwargs)
        refs.append(weakref.ref(state["ray_r"]))
        return state
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", fail)
    with pytest.raises(RuntimeError, match="Late power"):
        getattr(simulation, method)(r_grid=[100., 250.], z_grid=[100.], beam_batch_size=3)
    assert getattr(simulation, cache) is None
    assert simulation._intensity_ray_state_plan_cache == []


def test_ray_centered_intensity_uses_one_hermite_weight_not_its_square():
    from pyacoustics.solvers.bellhop.beam import compute_pressure_field_cerveny_ray_centered, _cerveny_hermite
    r = np.asarray([0., 100., 1000.])
    matrices = np.ones((1, 3))
    args = (np.asarray([500.]), np.asarray([170.]), r[None, :], matrices*100., matrices*1500.,
            (r/1500.)[None, :], matrices, (1500.*r)[None, :], matrices*0., matrices,
            matrices.astype(complex), matrices*0., np.asarray([3]), np.asarray([0.]), 1000., 1500., .1)
    coherent = compute_pressure_field_cerveny_ray_centered(*args)
    intensity = compute_pressure_field_cerveny_ray_centered(*args, coherent=False, return_intensity=True)
    window = _cerveny_hermite(70., 45.)
    assert 0 < window < 1 and np.linalg.norm(coherent) > 0
    np.testing.assert_allclose(intensity, np.abs(coherent)**2/window, rtol=1e-13)


def test_subfloor_batches_are_summed_before_tl_conversion(monkeypatch):
    from pyacoustics.solvers.bellhop import beam
    def weak_field(*args, **kwargs):
        ranges, depths = args[:2]
        count = len(args[8])
        raw = (count*5e-32)*np.asarray(ranges)[:, None]*np.ones((len(ranges), len(depths)))
        return np.zeros_like(raw), np.zeros_like(raw), raw
    monkeypatch.setattr(beam, "compute_gaussian_fields", weak_field)
    simulation = Simulation(config_for())
    tl = simulation.compute_incoherent_tl(r_grid=[100., 250.], z_grid=[100.], beam_batch_size=1)
    np.testing.assert_allclose(simulation._incoherent_intensity_cache[0], np.full((2, 1), 21*5e-32), rtol=1e-14)
    np.testing.assert_allclose(tl, np.full((2, 1), -10*np.log10(21*5e-32)), rtol=1e-14)


@pytest.mark.parametrize("value", [-1., np.nan, np.inf])
def test_invalid_power_is_not_published_as_tl(value):
    from pyacoustics.solvers.bellhop.beam import power_to_tl
    with pytest.raises(FloatingPointError, match="finite and nonnegative"):
        power_to_tl(np.asarray([[value]]))


@pytest.mark.parametrize("method", ["compute_incoherent_tl", "compute_semicoherent_tl"])
def test_invalid_or_legacy_batch_controls_are_not_ignored(method):
    for size in [-1, True, np.nan, 1.5]:
        with pytest.raises(ValueError, match="beam_batch_size"):
            getattr(Simulation(config_for()), method)(r_grid=[100.], z_grid=[100.], beam_batch_size=size)
    with pytest.raises(NotImplementedError, match="native"):
        getattr(Simulation(config_for(), mode="legacy"), method)(r_grid=[100.], z_grid=[100.], beam_batch_size=3)
