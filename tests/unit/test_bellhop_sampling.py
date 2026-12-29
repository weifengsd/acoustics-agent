"""Resolved angular sampling must follow the current run, not mutate input."""
from copy import deepcopy

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.schema import SSPLayer
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.bellhop.tl_parity import compute_native_tl_grid


def automatic_config():
    config = water_config(loss=0., beam="geometric_gaussian", step_m=2.)
    config.frequency = 200.
    config.geometry.receivers.ranges = [100., 200.]
    config.geometry.receivers.depths = [50., 100., 150.]
    config.solver.angles = (-20., 20.)
    config.solver.num_beams = 0
    return config


def expected_count(config, speed):
    return 2 + int(np.radians(np.ptp(config.solver.angles)) /
                   np.sqrt(speed / (6. * config.frequency * max(config.geometry.receivers.ranges))))


def test_auto_count_is_run_metadata_not_configuration_state():
    config = automatic_config()
    solver = PyBellhop(config)
    first = solver.run_beam_tracing()
    assert first["num_beams"] == expected_count(config, 1500.)
    assert config.solver.num_beams == 0
    config.frequency = 1000.
    second = solver.run_beam_tracing()
    assert second["num_beams"] == expected_count(config, 1500.)
    assert second["num_beams"] > first["num_beams"]
    assert second["d_alpha"] == np.radians(40.) / (second["num_beams"] - 1)


def test_auto_count_uses_the_requested_source_sound_speed():
    config = automatic_config()
    config.environment.ssp.data = [SSPLayer(0., 1500.), SSPLayer(200., 3000.)]
    config.geometry.source.depths = [25., 175.]
    solver = PyBellhop(config)
    for depth in config.geometry.source.depths:
        result = solver.run_beam_tracing(source_depth=depth)
        assert result["num_beams"] == expected_count(config, 1500. + 7.5 * depth)
        assert config.solver.num_beams == 0


@pytest.mark.parametrize("mode", ["C", "I", "S"])
@pytest.mark.parametrize("beam", ["geometric_gaussian", "geometric_hat", "cerveny_cartesian", "cerveny_ray_centered"])
def test_auto_tl_parity_uses_the_resolved_spacing(mode, beam):
    config = automatic_config()
    config.solver.beam_type = beam
    ranges = np.asarray(config.geometry.receivers.ranges)
    depths = np.asarray(config.geometry.receivers.depths)
    explicit = deepcopy(config)
    explicit.solver.num_beams = expected_count(config, 1500.)
    reference = compute_native_tl_grid(explicit, ranges, depths, run_type=mode)
    actual = compute_native_tl_grid(config, ranges, depths, run_type=mode)
    np.testing.assert_allclose(actual, reference, rtol=0., atol=1e-12)
    assert config.solver.num_beams == 0


@pytest.mark.parametrize("method", ["compute_coherent_tl", "compute_incoherent_tl", "compute_semicoherent_tl"])
def test_multisource_auto_sampling_matches_independent_sources(method):
    config = automatic_config()
    config.environment.ssp.data = [SSPLayer(0., 1500.), SSPLayer(200., 3000.)]
    config.geometry.source.depths = [25., 175.]
    ranges = np.asarray(config.geometry.receivers.ranges)
    depths = np.asarray(config.geometry.receivers.depths)
    simulation = Simulation(config)
    actual = getattr(simulation, method)(r_grid=ranges, z_grid=depths)
    independent = []
    for depth in config.geometry.source.depths:
        single = deepcopy(config)
        single.geometry.source.depths = [depth]
        single.solver.num_beams = 0
        independent.append(getattr(Simulation(single), method)(r_grid=ranges, z_grid=depths))
    np.testing.assert_allclose(actual, np.stack(independent), rtol=0., atol=1e-12)
    assert config.solver.num_beams == 0


def test_raw_ray_auto_sampling_does_not_freeze_the_input():
    config = automatic_config()
    rays = PyBellhop(config).run_ray_tracing()
    assert len(rays) == expected_count(config, 1500.)
    assert config.solver.num_beams == 0


@pytest.mark.parametrize("method", ["compute_coherent_tl", "compute_incoherent_tl", "compute_semicoherent_tl"])
def test_reused_simulation_auto_sampling_matches_current_frequency(method):
    config = automatic_config()
    simulation = Simulation(config)
    ranges = np.asarray(config.geometry.receivers.ranges)
    depths = np.asarray(config.geometry.receivers.depths)
    getattr(simulation, method)(r_grid=ranges, z_grid=depths)
    config.frequency = 1000.
    actual = getattr(simulation, method)(r_grid=ranges, z_grid=depths)
    fresh = getattr(Simulation(deepcopy(config)), method)(r_grid=ranges, z_grid=depths)
    np.testing.assert_array_equal(actual, fresh)
    assert config.solver.num_beams == 0


def test_sampling_audit_rejects_aperture_spacing_drift():
    from tools.audit_bellhop_sampling import angular_count
    assert angular_count(60., .1875) == 641
    for aperture, spacing in [(60., .7), (60., 0.), (60., np.nan), (90., .1)]:
        with pytest.raises(ValueError, match="Angular aperture"):
            angular_count(aperture, spacing)


def test_sampling_audit_cannot_pass_unconverged_or_missing_levels():
    from tools.audit_bellhop_sampling import relative_pressure_change, summarize
    with pytest.raises(ValueError, match="nonzero"):
        relative_pressure_change(np.ones((2, 3)), np.zeros((2, 3)))
    row = {"case": "test", "axis": "count", "complex_relative_l2": 0.,
           "native_change": None, "at_change": None}
    assert not summarize([row], 1e-3)[0]["native_converged"]
    rows = [row, {**row, "native_change": .1, "at_change": .1},
            {**row, "native_change": .01, "at_change": .01}]
    result = summarize(rows, 1e-3)[0]
    assert result["finest_parity_passed"]
    assert not result["native_converged"]
    assert not result["at_converged"]
