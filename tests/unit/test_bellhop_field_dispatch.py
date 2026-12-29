"""Raw SGB pressure and compatibility TL must use the same field kernel."""
import numpy as np

from pyacoustics.solvers.bellhop.beam import (
    compute_pressure_field_simple_gaussian_coherent,
    compute_tl_field_simple_gaussian_coherent,
)


def arguments():
    r = np.array([[0., 50., 100.]])
    return (np.array([25., 75.]), np.array([50., 60.]), r, np.full_like(r, 50.),
            (r/1500.).astype(complex), np.ones(r.shape, dtype=complex), np.zeros_like(r),
            r*1500., np.array([3]), np.array([0.]), 100., 1500., .1, 50.)


def test_legacy_sgb_tl_is_derived_from_raw_pressure():
    args = arguments()
    pressure = compute_pressure_field_simple_gaussian_coherent(*args)
    assert pressure.shape == (2, 2) and np.isfinite(pressure).all()
    assert np.linalg.norm(pressure) > 0.
    np.testing.assert_allclose(compute_tl_field_simple_gaussian_coherent(*args), -20*np.log10(abs(pressure)), rtol=1e-12)


def test_sgb_reflection_phase_is_consumed_once():
    args = list(arguments())
    args[6] = np.full_like(args[6], .8)
    legacy = compute_pressure_field_simple_gaussian_coherent(*args)
    args[5] = np.full_like(args[5], np.exp(.8j))
    native = compute_pressure_field_simple_gaussian_coherent(*args, reflection_phase_in_amplitude=True)
    np.testing.assert_allclose(native, legacy, rtol=1e-12, atol=1e-15)


def test_sgb_consumes_the_resolved_automatic_step():
    from copy import deepcopy
    from pyacoustics.benchmarks.bellhop_water import water_config
    from pyacoustics.simulation import Simulation
    c = water_config(beam="simple_gaussian", step_m=0.)
    c.solver.angles = (-10., 10.)
    c.solver.num_beams = 21
    c.geometry.receivers.ranges = [100., 200.]
    auto = Simulation(c)
    auto.compute_coherent_tl(r_grid=np.array([100., 200.]), z_grid=np.array([100.]))
    assert auto._coherent_ray_state_plan_cache[0]["effective_step_m"] == 1.
    assert np.linalg.norm(auto._coherent_pressure_cache[0]) > 0.
    explicit = deepcopy(c)
    explicit.solver.step_size = 1.
    sim = Simulation(explicit)
    sim.compute_coherent_tl(r_grid=np.array([100., 200.]), z_grid=np.array([100.]))
    np.testing.assert_array_equal(auto._coherent_pressure_cache[0], sim._coherent_pressure_cache[0])
    assert c.solver.step_size == 0.
