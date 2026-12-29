"""Path-integrated complex travel time, absorption and AT field regressions."""
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop3d_integration import coherent_pressure_metrics, water_benchmark_case as water_case
from pyacoustics.schema import SSPLayer
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D


def test_constant_water_complex_time_is_integrated_over_slanted_path():
    case = water_case()
    config = case.config
    config.environment.bottom.depth = 10000.
    config.environment.ssp.data[-1].depth = 10000.
    config.solver.elevation_angles = (30., 30.)
    config.solver.num_elevation_beams = config.solver.num_azimuth_beams = 1
    config.solver.azimuth_angles = (0., 0.)
    ray = PyBellhop3D(config).run_ray_tracing()[0]
    distance = np.sqrt(ray[0]**2+(ray[2]-ray[2][0])**2)
    speed = 1500.+1j*(.001/8.6858896)*1500.**2/(2*np.pi*config.frequency)
    np.testing.assert_allclose(ray[8], distance/speed, rtol=1e-12, atol=1e-12)
    assert np.iscomplexobj(ray[8]) and ray[8][-1].imag < 0


def test_lossless_ray_api_keeps_real_travel_time():
    ray = PyBellhop3D(water_case(loss=0.).config).run_ray_tracing()[0]
    assert not np.iscomplexobj(ray[8])


def test_reused_solver_refreshes_water_loss_after_environment_change():
    config = water_case(loss=0.).config
    solver = PyBellhop3D(config)
    assert not np.iscomplexobj(solver.run_ray_tracing()[0][8])
    for layer in config.environment.ssp.data:
        layer.attenuation = .001
    ray = solver.run_ray_tracing()[0]
    assert np.iscomplexobj(ray[8]) and ray[8][-1].imag < 0.


def test_reused_solver_refreshes_range_and_step_controls():
    config = water_case(loss=0.).config
    config.solver.num_elevation_beams = config.solver.num_azimuth_beams = 1
    config.solver.elevation_angles = config.solver.azimuth_angles = (0.,0.)
    config.solver.box_x = config.solver.box_y = None
    solver = PyBellhop3D(config)
    config.geometry.receivers.ranges = [2000.]
    config.solver.step_size = 2.
    ray = solver.run_ray_tracing()[0]
    assert ray[0][-1] >= 2200.
    assert ray[0][1] == pytest.approx(2.)


@pytest.mark.parametrize("value", [-.01, float("nan"), float("inf")])
def test_water_profile_rejects_invalid_loss(value):
    with pytest.raises(ValueError, match="attenuation"):
        PyBellhop3D(water_case(loss=value).config)


def test_h_profile_rejects_ambiguous_attenuation_depth_axis():
    config = water_case("hexahedral-3d").config
    config.environment.ssp.data[0].depth += 1.
    with pytest.raises(ValueError, match="placeholder depths"):
        PyBellhop3D(config)


@pytest.mark.parametrize("unit,loss", [("N", .0001), ("M", .001), ("F", .002), ("W", .01), ("Q", 100000.), ("L", .00001)])
def test_complex_pressure_matches_at_for_water_units(unit, loss):
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT is required for water oracle tests")
    metrics = coherent_pressure_metrics(water_case(unit=unit, loss=loss), Path(root)/"bin")
    assert metrics["complex_pressure_relative_l2"] < 2e-5


@pytest.mark.parametrize("kind", ["c-linear", "spline", "pchip", "n2-linear", "hexahedral-3d"])
@pytest.mark.parametrize("absorption", ["thorp", "francois-garrison"])
def test_volume_absorption_complex_pressure_matches_at(kind, absorption):
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT is required for water oracle tests")
    metrics = coherent_pressure_metrics(water_case(kind, loss=0., absorption=absorption), Path(root)/"bin")
    assert metrics["complex_pressure_relative_l2"] < 2e-5


@pytest.mark.parametrize("kind", ["c-linear", "spline", "pchip", "n2-linear"])
def test_depth_varying_water_loss_matches_at(kind):
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT is required for water oracle tests")
    case = water_case(kind)
    case.config.environment.ssp.data = [SSPLayer(0., 1510., attenuation=.0001),
        SSPLayer(50., 1505., attenuation=.0005), SSPLayer(125., 1500., attenuation=.001),
        SSPLayer(200., 1520., attenuation=.002)]
    metrics = coherent_pressure_metrics(case, Path(root)/"bin")
    assert metrics["complex_pressure_relative_l2"] < 1e-3


@pytest.mark.parametrize("run_type", ["I", "S"])
def test_incoherent_water_absorption_is_applied_once(run_type):
    from pyacoustics.solvers.bellhop3d.tl_parity import run_at_tl_grid_3d, compute_native_tl_grid_3d
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT is required for water oracle tests")
    case = water_case()
    args = (case.config, case.theta_grid_deg, case.r_grid, case.z_grid)
    reference = run_at_tl_grid_3d(*args, at_bin_path=Path(root)/"bin", run_type=run_type)
    native = compute_native_tl_grid_3d(*args, run_type=run_type)
    np.testing.assert_allclose(native, reference, atol=2e-4)


def test_absorbing_arrivals_retain_complex_delay():
    from pyacoustics.solvers.bellhop3d.arrivals import compute_arrival_grid_3d
    config = water_case().config
    config.solver.elevation_angles = (-2., 2.)
    config.solver.num_elevation_beams = 21
    config.geometry.receivers.ranges = [500.]
    data = compute_arrival_grid_3d(config)
    delays = np.concatenate([record.delays for record in data.arrivals.flat])
    assert delays.size > 0 and np.iscomplexobj(delays)
    assert np.all(delays.imag < 0)


def test_volume_absorption_with_elastic_bottom_matches_at():
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT is required for water oracle tests")
    case = water_case(absorption="thorp", loss=0.)
    bottom = case.config.environment.bottom
    bottom.type, bottom.c_p, bottom.c_s, bottom.density = "acousto-elastic", 1700., 400., 1.8
    bottom.attenuation_p, bottom.attenuation_s = .1, .05
    case.config.solver.elevation_angles = (-40.,40.)
    case.config.solver.num_elevation_beams = 81
    metrics = coherent_pressure_metrics(case, Path(root)/"bin")
    assert metrics["complex_pressure_relative_l2"] < 1e-3


def test_absorbing_arrival_complex_delay_matches_at():
    from pyacoustics.solvers.bellhop3d.arrival_parity import run_bellhop3d_arrival_parity
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT is required for water oracle tests")
    config = water_case().config
    config.geometry.receivers.ranges = [500.]
    config.solver.elevation_angles = (-2.,2.)
    config.solver.azimuth_angles = (-2.,2.)
    config.solver.num_elevation_beams = 21
    config.solver.num_azimuth_beams = 3
    metrics = run_bellhop3d_arrival_parity(config,at_bin_path=Path(root)/"bin")
    assert metrics.match_fraction == 1.
    assert metrics.delay_max_abs_s < 1e-6
