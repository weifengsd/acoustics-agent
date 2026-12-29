import copy
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
from pyacoustics.schema import Bathymetry3DModel
from pyacoustics.solvers.bellhop3d.tl_parity import (
    bellhop3d_tl_benchmark_row,
    compare_tl_grids_3d,
    compute_native_tl_grid_3d,
    run_at_tl_grid_3d,
)
from pyacoustics.solvers.bellhop3d.ray_parity import (
    compare_ray_records_3d,
    run_at_ray_records_3d,
)
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D


def test_compare_bellhop3d_tl_grids_reports_active_grid_metrics():
    at_tl = np.array([[[60.0, 62.0], [200.0, 64.0]]])
    native_tl = np.array([[[61.0, 61.5], [80.0, 66.0]]])

    metrics = compare_tl_grids_3d(at_tl, native_tl)
    row = bellhop3d_tl_benchmark_row(
        "bellhop3d-smoke",
        metrics,
        min_range_m=500.0,
        active_tl_max_db=110.0,
    )

    assert metrics.sample_count == 3
    assert metrics.at_active_count == 3
    assert metrics.native_active_count == 4
    assert metrics.at_only_active_count == 0
    assert metrics.native_only_active_count == 1
    assert metrics.native_weak_tail_count == 0
    assert np.isclose(metrics.active_overlap_fraction, 3.0 / 4.0)
    assert np.isclose(metrics.mae_db, (1.0 + 0.5 + 2.0) / 3.0)
    assert np.isclose(metrics.bias_db, (1.0 - 0.5 + 2.0) / 3.0)
    assert row["case"] == "bellhop3d-smoke"
    assert row["kind"] == "bellhop3d_tl"
    assert row["sample_count"] == 3
    assert row["at_active_count"] == 3
    assert row["native_active_count"] == 4
    assert row["at_only_active_count"] == 0
    assert row["native_only_active_count"] == 1
    assert row["native_weak_tail_count"] == 0
    assert np.isclose(row["active_overlap_fraction"], 3.0 / 4.0)
    assert row["min_range_m"] == 500.0
    assert row["active_tl_max_db"] == 110.0


def test_compare_bellhop3d_tl_grids_supports_range_and_shadow_mask():
    at_tl = np.array([[[55.0, 58.0, 120.0], [60.0, 62.0, 64.0]]])
    native_tl = np.array([[[90.0, 57.0, 121.0], [59.0, 61.0, 65.0]]])
    ranges = np.array([0.0, 1000.0, 2000.0])

    metrics = compare_tl_grids_3d(
        at_tl,
        native_tl,
        r_grid=ranges,
        min_range_m=500.0,
        active_tl_max_db=110.0,
    )

    assert metrics.sample_count == 3
    assert metrics.at_active_count == 3
    assert metrics.native_active_count == 3
    assert metrics.at_only_active_count == 0
    assert metrics.native_only_active_count == 0
    assert metrics.native_weak_tail_count == 1
    assert np.isclose(metrics.active_overlap_fraction, 1.0)
    assert np.isclose(metrics.mae_db, 1.0)
    assert np.isclose(metrics.max_abs_db, 1.0)


def test_native_bellhop3d_source_beam_pattern_tl_parity_when_at_is_available():
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    case = canonical_bellhop3d_benchmark_cases()[0]
    config = copy.deepcopy(case.config)
    config.geometry.source.beam_pattern = [(-20.0, -12.0), (0.0, 0.0), (20.0, -12.0)]

    at_tl = run_at_tl_grid_3d(
        config, case.theta_grid_deg, case.r_grid, case.z_grid, at_bin_path=bin_path
    )
    native_tl = compute_native_tl_grid_3d(config, case.theta_grid_deg, case.r_grid, case.z_grid)
    metrics = compare_tl_grids_3d(at_tl, native_tl, r_grid=case.r_grid, active_tl_max_db=190.0)

    assert metrics.active_overlap_fraction == 1.0
    assert metrics.mae_db < 1.0e-5
    assert metrics.p90_abs_db < 1.0e-5


def test_native_bellhop3d_surface_altimetry_tl_parity_when_at_is_available():
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    case = canonical_bellhop3d_benchmark_cases()[0]
    config = copy.deepcopy(case.config)
    config.environment.surface.altimetry_3d = Bathymetry3DModel(
        x=[-500.0, 2000.0], y=[-1000.0, 1000.0], z=[[0.0, 20.0], [0.0, 20.0]],
    )

    at_tl = run_at_tl_grid_3d(
        config, case.theta_grid_deg, case.r_grid, case.z_grid, at_bin_path=bin_path
    )
    native_tl = compute_native_tl_grid_3d(config, case.theta_grid_deg, case.r_grid, case.z_grid)
    metrics = compare_tl_grids_3d(at_tl, native_tl, r_grid=case.r_grid, active_tl_max_db=190.0)

    assert metrics.active_overlap_fraction == 1.0
    assert metrics.mae_db < 1.0e-5
    assert metrics.p90_abs_db < 1.0e-5


def test_native_bellhop3d_munk_focal_caustic_tl_parity_when_at_is_available():
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    from pyacoustics.benchmarks.at_presets import _munk_slanted_terrain_bellhop3d_config

    config = _munk_slanted_terrain_bellhop3d_config()
    config.project = "bellhop3d Munk focal caustic parity"
    theta_grid = np.array([0.0])
    r_grid = np.arange(1700.0, 2101.0, 20.0)
    z_grid = np.arange(850.0, 1151.0, 25.0)

    # This focused window straddles the first Munk focal caustic.  Confirm
    # that the pressure-field comparison actually exercises DetQ sign flips.
    rays = PyBellhop3D(config).run_ray_tracing(include_phi=True)
    caustic_ray_count = 0
    for ray in rays:
        det_q = ray[3] * ray[6] - ray[4] * ray[5]
        if np.any(np.real(det_q[1:-1]) * np.real(det_q[2:]) < 0.0):
            caustic_ray_count += 1
    assert caustic_ray_count >= 20

    at_tl = run_at_tl_grid_3d(config, theta_grid, r_grid, z_grid, at_bin_path=bin_path)
    native_tl = compute_native_tl_grid_3d(config, theta_grid, r_grid, z_grid)
    metrics = compare_tl_grids_3d(at_tl, native_tl, r_grid=r_grid, active_tl_max_db=160.0)

    assert metrics.sample_count == 273
    assert metrics.active_overlap_fraction == 1.0
    assert metrics.mae_db < 0.25
    assert metrics.p90_abs_db < 0.15


def test_native_bellhop3d_curvilinear_bottom_ray_parity_when_at_is_available():
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    case = canonical_bellhop3d_benchmark_cases()[0]
    config = copy.deepcopy(case.config)
    config.project = "bellhop3d curvilinear bottom parity"
    config.environment.bottom.bathymetry_3d = Bathymetry3DModel(
        x=[-200.0, 0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0],
        y=[-200.0, 0.0, 200.0],
        z=[
            [204.0, 200.0, 204.0, 216.0, 236.0, 264.0, 300.0, 344.0],
            [200.0, 196.0, 200.0, 212.0, 232.0, 260.0, 296.0, 340.0],
            [204.0, 200.0, 204.0, 216.0, 236.0, 264.0, 300.0, 344.0],
        ],
        interpolation="C",
    )
    config.geometry.receivers.ranges = [500.0, 1000.0]
    config.geometry.receivers.depths = [75.0, 100.0, 125.0]
    config.solver.elevation_angles = (-20.0, 20.0)
    config.solver.num_elevation_beams = 41
    config.solver.azimuth_angles = (0.0, 0.0)
    config.solver.num_azimuth_beams = 1
    config.solver.step_size = 1.0
    config.solver.box_x = 1200.0
    config.solver.box_y = 200.0
    config.solver.box_z = 400.0

    at_records = run_at_ray_records_3d(config, at_bin_path=bin_path)
    metrics = compare_ray_records_3d(at_records, config, max_range_m=1000.0)

    assert metrics.at_ray_count == 41
    assert metrics.matched_ray_count == 41
    assert metrics.depth_mae_m < 1.0e-3
    assert metrics.depth_p90_abs_m < 1.0e-3
    assert metrics.bottom_bounce_match_fraction == 1.0


def test_native_bellhop3d_long_format_province_tl_parity_when_at_is_available():
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    case = canonical_bellhop3d_benchmark_cases()[0]
    config = copy.deepcopy(case.config)
    config.project = "bellhop3d long format province parity"
    config.environment.bottom.type = "acousto-elastic"
    config.environment.bottom.bathymetry_3d = Bathymetry3DModel(
        x=[-1000.0, 2000.0],
        y=[-1000.0, 1000.0],
        z=[[200.0, 200.0], [200.0, 200.0]],
        province_indices=[[1, 1], [1, 1]],
        province_properties=[(1700.0, 700.0, 1.8, 0.05, 0.02)],
    )

    at_tl = run_at_tl_grid_3d(
        config, case.theta_grid_deg, case.r_grid, case.z_grid, at_bin_path=bin_path
    )
    native_tl = compute_native_tl_grid_3d(config, case.theta_grid_deg, case.r_grid, case.z_grid)
    metrics = compare_tl_grids_3d(at_tl, native_tl, r_grid=case.r_grid, active_tl_max_db=190.0)

    assert metrics.active_overlap_fraction == 1.0
    assert metrics.mae_db < 1.0e-5
    assert metrics.p90_abs_db < 1.0e-5


def test_native_bellhop3d_grain_size_province_tl_parity_when_at_is_available():
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    case = canonical_bellhop3d_benchmark_cases()[0]
    config = copy.deepcopy(case.config)
    config.project = "bellhop3d grain-size province parity"
    config.environment.bottom.type = "grain-size"
    config.environment.bottom.grain_size_phi = 3.0
    config.environment.bottom.bathymetry_3d = Bathymetry3DModel(
        x=[-1000.0, 2000.0],
        y=[-1000.0, 1000.0],
        z=[[200.0, 200.0], [200.0, 200.0]],
        province_indices=[[1, 1], [1, 1]],
        province_grain_sizes=[3.0],
    )

    at_tl = run_at_tl_grid_3d(
        config, case.theta_grid_deg, case.r_grid, case.z_grid, at_bin_path=bin_path
    )
    native_tl = compute_native_tl_grid_3d(config, case.theta_grid_deg, case.r_grid, case.z_grid)
    metrics = compare_tl_grids_3d(at_tl, native_tl, r_grid=case.r_grid, active_tl_max_db=190.0)

    assert metrics.active_overlap_fraction == 1.0
    assert metrics.mae_db < 1.0e-5
    assert metrics.p90_abs_db < 1.0e-5


@pytest.mark.parametrize("run_type", ("I", "S"))
def test_native_bellhop3d_intensity_tl_parity_when_at_is_available(run_type):
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        pytest.skip("AT_BIN_PATH is not set")
    bin_path = Path(at_bin)
    if not (bin_path / "bellhop3d.exe").exists() and not (bin_path / "bellhop3d").exists():
        pytest.skip("AT bellhop3d executable is not available")

    case = canonical_bellhop3d_benchmark_cases()[0]
    at_tl = run_at_tl_grid_3d(
        case.config, case.theta_grid_deg, case.r_grid, case.z_grid, at_bin_path=bin_path, run_type=run_type
    )
    native_tl = compute_native_tl_grid_3d(
        case.config, case.theta_grid_deg, case.r_grid, case.z_grid, run_type=run_type
    )
    metrics = compare_tl_grids_3d(at_tl, native_tl, r_grid=case.r_grid, active_tl_max_db=190.0)

    assert metrics.active_overlap_fraction == 1.0
    assert metrics.mae_db < 1.0e-5
    assert metrics.p90_abs_db < 1.0e-5
