"""Batching preserves the full fan and pressure, never partial field caches."""
from copy import deepcopy
import weakref

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.bellhop.resources import BeamStateBudgetError


def config_for(beam="geometric_gaussian", loss=.001):
    config = water_config(beam=beam, loss=loss, step_m=2.)
    config.frequency = 200.
    config.geometry.receivers.ranges = [100., 250.]
    config.geometry.receivers.depths = [50., 100., 150.]
    config.solver.angles = (-20., 20.)
    config.solver.num_beams = 21
    return config


@pytest.mark.parametrize("beam", ["geometric_hat", "geometric_gaussian", "cerveny_cartesian", "cerveny_ray_centered"])
@pytest.mark.parametrize("loss", [0., .001])
def test_sliced_states_are_exact_full_fan_rows(beam, loss):
    config = config_for(beam, loss)
    full = PyBellhop(config).run_beam_tracing()
    solver = PyBellhop(deepcopy(config))
    for state in solver.iter_beam_batches(8):
        plan = state["beam_state_plan"]
        start, stop = plan["beam_start"], plan["beam_stop"]
        assert plan["total_beams"] == 21
        assert state["d_alpha"] == full["d_alpha"]
        for name, values in state.items():
            if isinstance(values, np.ndarray):
                np.testing.assert_array_equal(values, full[name][start:stop])
        del state


@pytest.mark.parametrize("beam", ["geometric_hat", "geometric_gaussian", "cerveny_cartesian", "cerveny_ray_centered"])
@pytest.mark.parametrize("source_type", ["point", "line"])
def test_batched_coherent_pressure_matches_dense(beam, source_type):
    config = config_for(beam)
    config.solver.source_type = source_type
    config.geometry.source.depths = [50., 100.]
    dense = Simulation(config)
    dense.compute_coherent_tl(r_grid=[100., 250.], z_grid=[50., 100., 150.])
    for size in [1, 8, 50]:
        batched = Simulation(config)
        batched.compute_coherent_tl(r_grid=[100., 250.], z_grid=[50., 100., 150.], beam_batch_size=size)
        np.testing.assert_allclose(batched._coherent_pressure_cache[0], dense._coherent_pressure_cache[0], rtol=1e-12, atol=1e-15)


def test_batched_auto_fan_matches_dense():
    config = config_for()
    config.solver.num_beams = 0
    dense = Simulation(config)
    dense.compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.])
    batched = Simulation(config)
    batched.compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.], beam_batch_size=3)
    np.testing.assert_allclose(batched._coherent_pressure_cache[0], dense._coherent_pressure_cache[0], rtol=1e-12, atol=1e-15)
    assert config.solver.num_beams == 0


def test_batching_keeps_total_count_under_a_smaller_state_budget():
    config = config_for()
    full = PyBellhop(config).run_beam_tracing()
    config.solver.max_beam_state_mib = full["beam_state_plan"]["estimated_mib"] / 2.
    with pytest.raises(BeamStateBudgetError):
        Simulation(config).compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.])
    batched = Simulation(config)
    batched.compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.], beam_batch_size=3)
    assert sum(p["beams"] for p in batched._coherent_ray_state_plan_cache) == 21
    assert all(p["estimated_mib"] <= config.solver.max_beam_state_mib for p in batched._coherent_ray_state_plan_cache)


def test_previous_chunk_is_released_before_next_trace(monkeypatch):
    original = PyBellhop.run_beam_tracing
    refs = []
    def tracked(self, *args, **kwargs):
        if refs:
            assert refs[-1]() is None
        state = original(self, *args, **kwargs)
        refs.append(weakref.ref(state["ray_r"]))
        return state
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", tracked)
    simulation = Simulation(config_for())
    simulation.compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.], beam_batch_size=3)
    assert len(refs) == 7 and all(ref() is None for ref in refs)


def test_failed_late_chunk_does_not_publish_partial_pressure(monkeypatch):
    simulation = Simulation(config_for())
    simulation.compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.])
    original = PyBellhop.run_beam_tracing
    calls = 0
    def fail_late(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("Injected late chunk failure")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(PyBellhop, "run_beam_tracing", fail_late)
    with pytest.raises(RuntimeError, match="late chunk"):
        simulation.compute_coherent_tl(r_grid=[100., 250.], z_grid=[100.], beam_batch_size=3)
    assert simulation._coherent_pressure_cache is None and simulation._coherent_tl_cache is None
    assert simulation._coherent_ray_state_plan_cache == []


@pytest.mark.parametrize("size", [-1, True, 1.5, np.nan])
def test_invalid_batch_size_is_rejected(size):
    with pytest.raises(ValueError, match="beam_batch_size"):
        Simulation(config_for()).compute_coherent_tl(r_grid=[100.], z_grid=[100.], beam_batch_size=size)


def test_huge_fan_rejected_before_angle_vector_even_with_small_batch(monkeypatch):
    config = config_for()
    config.solver.num_beams = 10**9
    solver = PyBellhop(config)
    def forbidden(*args, **kwargs):
        pytest.fail("Huge angle vector allocated before admission")
    monkeypatch.setattr(np, "linspace", forbidden)
    with pytest.raises(BeamStateBudgetError):
        solver.run_beam_tracing(beam_slice=slice(0, 3))


@pytest.mark.parametrize("beam", ["geometric_hat", "geometric_gaussian"])
def test_source_pattern_and_volume_loss_are_not_normalized_per_batch(beam):
    config = config_for(beam, loss=0.)
    config.environment.absorption_model = "thorp"
    config.geometry.source.beam_pattern = [(-20., -40.), (0., 0.), (20., -12.)]
    dense = Simulation(config)
    dense.compute_coherent_tl(r_grid=[100., 250.], z_grid=[50., 100., 150.])
    batched = Simulation(config)
    batched.compute_coherent_tl(r_grid=[100., 250.], z_grid=[50., 100., 150.], beam_batch_size=3)
    np.testing.assert_allclose(batched._coherent_pressure_cache[0], dense._coherent_pressure_cache[0], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("selection", [slice(-1, 3), slice(3, 3), slice(0, 22), slice(0, 3, 2), [0, 1]])
def test_invalid_beam_slice_is_rejected(selection):
    with pytest.raises(ValueError, match="beam_slice"):
        PyBellhop(config_for()).run_beam_tracing(beam_slice=selection)


def test_legacy_mode_does_not_silently_ignore_native_batching():
    simulation = Simulation(config_for(), mode="legacy")
    with pytest.raises(NotImplementedError, match="native coherent"):
        simulation.compute_coherent_tl(r_grid=[100.], z_grid=[100.], beam_batch_size=3)
