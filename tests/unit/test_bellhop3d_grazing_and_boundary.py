"""Regression checks for Bellhop3D horizontal grazing rays and AT boundary parity."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.benchmarks.at_presets import (
    canonical_bellhop3d_arrival_benchmark_cases,
    canonical_bellhop3d_benchmark_cases,
)
from pyacoustics.solvers.bellhop3d.arrival_parity import (
    compare_arrival_data_3d,
    compute_native_arrival_data_3d,
    run_at_arrival_data_3d,
)
from pyacoustics.solvers.bellhop3d.boundary import apply_ssp_interface_curvature_correction_3d
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from pyacoustics.solvers.bellhop3d.tl_parity import (
    compare_tl_grids_3d,
    compute_native_tl_grid_3d,
    run_at_tl_grid_3d,
)


def _at_bellhop3d_dir() -> Path | None:
    at_bin = os.environ.get("AT_BIN_PATH")
    if not at_bin:
        return None
    directory = Path(at_bin)
    if (directory / "bellhop3d").is_file() or (directory / "bellhop3d.exe").is_file():
        return directory
    return None


def test_grazing_ray_on_c_linear_vertex_traces_without_divergence():
    case = next(
        c for c in canonical_bellhop3d_arrival_benchmark_cases() if "munk-slanted-terrain-oblique" in c.name
    )
    cfg = copy.deepcopy(case.config)
    cfg.solver.elevation_angles = (0.0, 0.0)
    cfg.solver.num_elevation_beams = 1
    cfg.solver.azimuth_angles = (25.0, 25.0)
    cfg.solver.num_azimuth_beams = 1

    rays = PyBellhop3D(cfg).run_ray_tracing()
    assert len(rays) == 1
    x, y, z, q11, q12, q21, q22 = rays[0][:7]
    assert len(x) < 2000
    assert float(np.hypot(x[-1], y[-1])) > 3000.0
    for arr in (x, y, z, q11, q12, q21, q22):
        assert np.all(np.isfinite(arr))


def test_non_grazing_ssp_interface_curvature_jump_remains_active():
    c_bnd = 1500.0
    elev = np.radians(10.0)
    azim = np.radians(25.0)
    xi = np.cos(elev) * np.cos(azim) / c_bnd
    eta = np.cos(elev) * np.sin(azim) / c_bnd
    zeta = np.sin(elev) / c_bnd
    p11 = 1.0 / c_bnd + 0.0j
    p22 = 1.0 / c_bnd + 0.0j
    q11 = 100.0 + 0.0j
    q22 = 100.0 + 0.0j
    dc_dz_jump = 0.0129775 - (-0.04852)

    p11_out, p12_out, p21_out, p22_out = apply_ssp_interface_curvature_correction_3d(
        p11, 0.0j, 0.0j, p22,
        q11, 0.0j, 0.0j, q22,
        xi, eta, zeta, c_bnd,
        0.0, 0.0, -1.0,
        0.0, 0.0, dc_dz_jump,
        0.0,
    )
    assert abs(p11_out - p11) > 1.0e-5
    assert np.isfinite(p11_out) and np.isfinite(p22_out)
    assert abs(p12_out) < 1.0e-12 and abs(p21_out) < 1.0e-12


def test_munk_slanted_terrain_oblique_arrivals_finite_and_at_parity():
    case = next(
        c for c in canonical_bellhop3d_arrival_benchmark_cases() if "munk-slanted-terrain-oblique" in c.name
    )
    nat_data = compute_native_arrival_data_3d(
        case.config, tolerance_m=case.tolerance_m, max_arrivals=case.max_arrivals
    )
    nat_rec = nat_data.arrivals[0, 0, 0, 0]
    assert nat_rec.count >= 49
    assert np.all(np.isfinite(nat_rec.amplitudes))
    assert np.all(np.isfinite(nat_rec.delays))

    at_dir = _at_bellhop3d_dir()
    if at_dir is None:
        pytest.skip("AT_BIN_PATH with bellhop3d required for AT comparison")

    at_data = run_at_arrival_data_3d(case.config, at_bin_path=at_dir, run_type=case.run_type)
    metrics = compare_arrival_data_3d(
        at_data,
        nat_data,
        delay_tolerance_s=case.delay_tolerance_s,
        angle_tolerance_deg=case.angle_tolerance_deg,
    )
    assert metrics.unmatched_native_count == 0
    assert metrics.matched_count >= 49
    assert metrics.delay_mae_s < 5.0e-4
    assert metrics.amplitude_median_relative_error < 0.2
    assert metrics.launch_declination_mae_deg < 0.6
    assert metrics.launch_azimuth_mae_deg < 0.5
    assert metrics.receiver_declination_mae_deg < 0.5
    assert metrics.receiver_azimuth_mae_deg < 0.5
    assert metrics.bounce_match_fraction == 1.0


def test_munk_slanted_terrain_coherent_tl_interior_range_parity():
    at_dir = _at_bellhop3d_dir()
    if at_dir is None:
        pytest.skip("AT_BIN_PATH with bellhop3d required for AT comparison")

    case = next(
        c for c in canonical_bellhop3d_benchmark_cases() if c.name == "bellhop3d-munk-slanted-terrain-coherent-tl"
    )
    interior_r = case.r_grid[case.r_grid < 10000.0]
    at_tl = run_at_tl_grid_3d(
        case.config, case.theta_grid_deg, interior_r, case.z_grid, at_bin_path=at_dir, run_type=case.run_type
    )
    nat_tl = compute_native_tl_grid_3d(
        case.config, case.theta_grid_deg, interior_r, case.z_grid, run_type=case.run_type
    )
    metrics = compare_tl_grids_3d(
        at_tl,
        nat_tl,
        r_grid=interior_r,
        min_range_m=case.min_range_m,
        active_tl_max_db=case.active_tl_max_db,
    )
    assert metrics.max_abs_db < 0.05
    assert metrics.native_weak_tail_count <= 85
