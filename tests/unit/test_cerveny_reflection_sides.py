"""Cerveny propagation cannot interpolate through a specular state jump."""
import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.solvers.bellhop.core import PyBellhop


@pytest.mark.parametrize("beam", ["cerveny_cartesian", "cerveny_ray_centered"])
@pytest.mark.parametrize("angle", [-20., 20.])
def test_cerveny_records_both_sides_of_one_reflection(beam, angle):
    config = water_config(beam=beam, step_m=.5)
    config.geometry.receivers.ranges = [500.]
    config.solver.angles = (angle, angle)
    config.solver.num_beams = 1
    state = PyBellhop(config).run_beam_tracing()
    n = int(state["ray_npts"][0])
    count = state["ray_top_bnc"][0, :n]+state["ray_bot_bnc"][0, :n]
    events = np.flatnonzero(np.diff(count)>0)+1
    assert len(events) == 1
    j = int(events[0])
    np.testing.assert_allclose(state["ray_r"][0, j-1], state["ray_r"][0, j], rtol=0., atol=1e-10)
    np.testing.assert_allclose(state["ray_z"][0, j-1], state["ray_z"][0, j], rtol=0., atol=1e-10)
    np.testing.assert_allclose(state["ray_tau"][0, j-1], state["ray_tau"][0, j], rtol=0., atol=1e-12)
    np.testing.assert_allclose(state["ray_zeta"][0, j-1], -state["ray_zeta"][0, j], rtol=1e-12)
    assert state["amplitude_has_reflection_phase"]


@pytest.mark.parametrize("beam", ["cartesian", "ray_centered"])
def test_complex_amplitude_reflection_phase_is_consumed_once(beam):
    from pyacoustics.solvers.bellhop.beam import (
        compute_pressure_field_cerveny_cartesian, compute_pressure_field_cerveny_ray_centered,
    )
    r = np.asarray([0., 100., 1000.])
    one = np.ones((1, 3))
    common = (np.asarray([500.]), np.asarray([100.]), r[None, :], one*100., one*1500., (r/1500.)[None, :])
    dynamics = (one, (1500.*r)[None, :], one*0., one)
    amplitude = one.astype(complex)
    phase = one*0.
    tail = (amplitude, phase, np.asarray([3]), np.asarray([0.]), 1000., 1500., .05)
    if beam == "cartesian":
        args = common+(one/1500., one*0.)+dynamics+(one*0., one*0.)+tail
        kernel = compute_pressure_field_cerveny_cartesian
    else:
        args = common+dynamics+tail
        kernel = compute_pressure_field_cerveny_ray_centered
    baseline = kernel(*args)
    theta = np.pi/3.
    amplitude[:] = np.exp(1j*theta)
    phase[:] = theta
    actual = kernel(*args, reflection_phase_in_amplitude=True)
    np.testing.assert_allclose(actual, baseline*np.exp(1j*theta), rtol=1e-13)
    assert np.linalg.norm(baseline)>0
    assert not np.allclose(actual, kernel(*args), rtol=1e-3, atol=1e-12)


def test_reflection_side_budget_cannot_write_past_capacity(monkeypatch):
    from pyacoustics.solvers.bellhop import core
    config = water_config(beam="cerveny_ray_centered", step_m=.5)
    config.environment.bottom.depth = 1.
    config.environment.ssp.data[-1].depth = 1.
    config.geometry.source.depths = [.5]
    config.geometry.receivers.ranges = [100.]
    config.solver.angles = (45., 45.)
    config.solver.num_beams = 1
    monkeypatch.setattr(core, "MAX_STEPS", 30)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        PyBellhop(config).run_beam_tracing()


@pytest.mark.parametrize("beam", ["cerveny_cartesian", "cerveny_ray_centered"])
def test_default_and_explicit_cerveny_boxes_match_writer_rule(beam):
    config = water_config(beam=beam, step_m=2.)
    config.geometry.receivers.ranges = [300.]
    config.solver.angles = (-10., 10.)
    config.solver.num_beams = 3
    default = PyBellhop(config).run_beam_tracing()
    explicit = PyBellhop(config).run_beam_tracing(trace_range_m=330.)
    for key, value in default.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, explicit[key])
