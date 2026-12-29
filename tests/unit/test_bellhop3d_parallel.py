"""Cross-platform multi-core Bellhop3D parity and thread-control tests."""

from __future__ import annotations

import copy

import numba
import numpy as np
import pytest

from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
from pyacoustics.solvers.bellhop3d.beam import (
    compute_pressure_field_receiver_grid_3d,
    compute_pressure_field_receiver_grid_3d_parallel,
)
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from pyacoustics.solvers.bellhop3d.tl_parity import compute_native_tl_grid_3d


def _small_case():
    case = canonical_bellhop3d_benchmark_cases()[0]
    cfg = copy.deepcopy(case.config)
    cfg.solver.num_elevation_beams = 41
    cfg.solver.num_azimuth_beams = 7
    cfg.solver.step_size = 50.0
    theta = np.asarray(case.theta_grid_deg, dtype=np.float64)
    r_grid = np.asarray(case.r_grid, dtype=np.float64)
    z_grid = np.asarray(case.z_grid, dtype=np.float64)
    return cfg, theta, r_grid, z_grid


@pytest.mark.parametrize(
    ("incoherent", "semicoherent"),
    [(False, False), (True, False), (True, True)],
)
def test_fused_parallel_matches_serial_bellhop3d_field(incoherent, semicoherent):
    cfg, theta, r_grid, z_grid = _small_case()
    solver = PyBellhop3D(cfg)

    beam_data = solver.run_beam_tracing(semicoherent=semicoherent)
    serial = compute_pressure_field_receiver_grid_3d(
        theta, r_grid, z_grid,
        beam_data["rays_x"], beam_data["rays_y"], beam_data["rays_z"],
        beam_data["rays_q11"], beam_data["rays_q12"], beam_data["rays_q21"], beam_data["rays_q22"],
        beam_data["rays_amp"], beam_data["rays_tau"], beam_data["rays_kmah"],
        beam_data["rays_cpath"], beam_data["rays_phi"], beam_data["rays_elev"],
        beam_data["freq"], beam_data["c_src"],
        0.0, 0.0,
        beam_data["d_azim"], beam_data["d_elev"],
        incoherent,
        rays_terminal_derivatives=beam_data["rays_terminal_derivatives"],
    )

    parallel = solver.compute_receiver_grid_pressure(
        theta, r_grid, z_grid,
        incoherent=incoherent,
        semicoherent=semicoherent,
        parallel=True,
    )

    denom = max(float(np.linalg.norm(serial)), 1.0e-30)
    rel_l2 = float(np.linalg.norm(parallel - serial)) / denom
    assert rel_l2 < 1.0e-13


def test_parallel_beam_accumulator_matches_serial():
    cfg, theta, r_grid, z_grid = _small_case()
    solver = PyBellhop3D(cfg)
    beam_data = solver.run_beam_tracing()

    serial = compute_pressure_field_receiver_grid_3d(
        theta, r_grid, z_grid,
        beam_data["rays_x"], beam_data["rays_y"], beam_data["rays_z"],
        beam_data["rays_q11"], beam_data["rays_q12"], beam_data["rays_q21"], beam_data["rays_q22"],
        beam_data["rays_amp"], beam_data["rays_tau"], beam_data["rays_kmah"],
        beam_data["rays_cpath"], beam_data["rays_phi"], beam_data["rays_elev"],
        beam_data["freq"], beam_data["c_src"],
        0.0, 0.0,
        beam_data["d_azim"], beam_data["d_elev"],
        False,
        rays_terminal_derivatives=beam_data["rays_terminal_derivatives"],
    )
    parallel = compute_pressure_field_receiver_grid_3d_parallel(
        theta, r_grid, z_grid,
        beam_data["rays_x"], beam_data["rays_y"], beam_data["rays_z"],
        beam_data["rays_q11"], beam_data["rays_q12"], beam_data["rays_q21"], beam_data["rays_q22"],
        beam_data["rays_amp"], beam_data["rays_tau"], beam_data["rays_kmah"],
        beam_data["rays_cpath"], beam_data["rays_phi"], beam_data["rays_elev"],
        beam_data["freq"], beam_data["c_src"],
        0.0, 0.0,
        beam_data["d_azim"], beam_data["d_elev"],
        False,
        rays_terminal_derivatives=beam_data["rays_terminal_derivatives"],
        n_chunks=4,
    )

    denom = max(float(np.linalg.norm(serial)), 1.0e-30)
    assert float(np.linalg.norm(parallel - serial)) / denom < 1.0e-13


def test_num_threads_is_restored_and_simulation_env_toggle_matches(monkeypatch):
    cfg, theta, r_grid, z_grid = _small_case()
    solver = PyBellhop3D(cfg)

    before_threads = numba.get_num_threads()
    p_single = solver.compute_receiver_grid_pressure(
        theta, r_grid, z_grid, parallel=True, num_threads=1
    )
    assert numba.get_num_threads() == before_threads

    p_multi = solver.compute_receiver_grid_pressure(
        theta, r_grid, z_grid, parallel=True, num_threads=2
    )
    assert numba.get_num_threads() == before_threads
    assert float(np.linalg.norm(p_multi - p_single)) / max(float(np.linalg.norm(p_single)), 1.0e-30) < 1.0e-13

    monkeypatch.setenv("PYACOUSTICS_BELLHOP3D_PARALLEL", "0")
    tl_serial = compute_native_tl_grid_3d(cfg, theta, r_grid, z_grid)
    monkeypatch.setenv("PYACOUSTICS_BELLHOP3D_PARALLEL", "1")
    tl_parallel = compute_native_tl_grid_3d(cfg, theta, r_grid, z_grid)
    np.testing.assert_allclose(tl_parallel, tl_serial, rtol=1.0e-12, atol=1.0e-12)
