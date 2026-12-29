"""Cross-platform multi-core parallel Bellhop3D ray-tracing and beam synthesis.

Uses Numba ``@njit(parallel=True)`` with ``prange``, thread-private reusable
ray workspaces, and deterministic chunked pressure reduction. Runs natively in
full FP64 across macOS (Apple Silicon / Intel), Windows, and Linux with zero
external GPU or compiler dependencies.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from pyacoustics.environment import (
    evaluate_hexahedral_ssp_3d,
    evaluate_linear_ssp,
    evaluate_n2linear_ssp,
    evaluate_spline_ssp,
)
from pyacoustics.solvers.bellhop3d.beam import _accumulate_single_ray_receiver_grid_3d
from pyacoustics.solvers.bellhop3d.step import evaluate_ssp_3d
from pyacoustics.solvers.bellhop3d.tracer import trace_single_ray_3d
from pyacoustics.solvers.bellhop3d.water import water_medium_3d


@njit(fastmath=False)
def _evaluate_source_sound_speed_3d(
    x_0: float,
    y_0: float,
    z_0: float,
    ssp_type: int,
    z_arr: np.ndarray,
    c_arr: np.ndarray,
    c_coeffs: np.ndarray,
    ssp3d_x: np.ndarray,
    ssp3d_y: np.ndarray,
    ssp3d_z: np.ndarray,
    ssp3d_c: np.ndarray,
    water_z=None,
    water_c=None,
    water_coefficients=None,
) -> float:
    if ssp_type == 0:
        c_0, _, _ = evaluate_linear_ssp(z_0, z_arr, c_arr)
    elif ssp_type == 1:
        c_0, _, _ = evaluate_spline_ssp(z_0, z_arr, c_coeffs)
    elif ssp_type == 2:
        c_0, _, _ = evaluate_n2linear_ssp(z_0, z_arr, c_arr)
    else:
        c_0, _, _, _, _ = evaluate_hexahedral_ssp_3d(
            x_0, y_0, z_0, ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c
        )
    if water_z is not None:
        initial_medium = evaluate_ssp_3d(
            x_0, y_0, z_0, ssp_type, z_arr, c_arr, c_coeffs,
            ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c,
        )
        initial_medium, _ = water_medium_3d(
            z_0, ssp_type, initial_medium, water_z, water_c, water_coefficients
        )
        c_0 = initial_medium[0]
    return c_0


@njit(parallel=True, fastmath=True)
def trace_and_accumulate_receiver_grid_3d_parallel(
    x_0: float,
    y_0: float,
    z_0: float,
    azimuths: np.ndarray,
    elevations: np.ndarray,
    elevation_amplitudes: np.ndarray,
    h: float,
    z_surface: float,
    ati_x: np.ndarray,
    ati_y: np.ndarray,
    ati_z: np.ndarray,
    bty_x: np.ndarray,
    bty_y: np.ndarray,
    bty_z: np.ndarray,
    z_bottom_flat: float,
    ati_curvilinear: bool,
    bty_curvilinear: bool,
    bty_province_indices: np.ndarray,
    bty_province_cp: np.ndarray,
    bty_province_cs: np.ndarray,
    bty_province_rho: np.ndarray,
    bty_province_alpha: np.ndarray,
    bty_province_alpha_s: np.ndarray,
    bty_province_grain_speed_ratio: np.ndarray,
    bty_province_grain_density: np.ndarray,
    bty_province_grain_loss_parameter: np.ndarray,
    surf_rho: float,
    surf_c: float,
    surf_c_s: float,
    surf_alpha: float,
    surf_alpha_s: float,
    bot_rho: float,
    bot_c: float,
    bot_c_s: float,
    bot_alpha: float,
    bot_alpha_s: float,
    bot_grain_speed_ratio: float,
    bot_grain_loss_parameter: float,
    ati_media_r: np.ndarray,
    ati_geo_cp: np.ndarray,
    ati_geo_cs: np.ndarray,
    ati_geo_rho: np.ndarray,
    ati_geo_alpha: np.ndarray,
    ati_geo_alpha_s: np.ndarray,
    bty_media_r: np.ndarray,
    bty_geo_cp: np.ndarray,
    bty_geo_cs: np.ndarray,
    bty_geo_rho: np.ndarray,
    bty_geo_alpha: np.ndarray,
    bty_geo_alpha_s: np.ndarray,
    surface_refl_angles: np.ndarray,
    surface_refl_amp: np.ndarray,
    surface_refl_phase: np.ndarray,
    bottom_refl_angles: np.ndarray,
    bottom_refl_amp: np.ndarray,
    bottom_refl_phase: np.ndarray,
    r_max: float,
    box_x: float,
    box_y: float,
    box_z: float,
    ssp_type: int,
    z_arr: np.ndarray,
    c_arr: np.ndarray,
    c_coeffs: np.ndarray,
    ssp3d_x: np.ndarray,
    ssp3d_y: np.ndarray,
    ssp3d_z: np.ndarray,
    ssp3d_c: np.ndarray,
    theta_grid_deg: np.ndarray,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    freq: float,
    d_azim: float,
    d_elev: float,
    incoherent: bool,
    semicoherent: bool,
    water_density: float,
    max_steps: int,
    n_chunks: int,
    water_z=None,
    water_c=None,
    water_coefficients=None,
):
    """Fused multi-core Bellhop3D ray tracer and polar receiver-grid accumulator.

    Each worker chunk allocates a single reusable FP64 ray workspace and
    accumulates its strided subset of ``(azimuth, elevation)`` rays directly
    into a thread-private pressure buffer, eliminating per-ray heap copies and
    ``numba.typed.List`` marshaling. Final summation is performed in fixed
    chunk order for cross-platform FP64 reproducibility.
    """
    n_azim = len(azimuths)
    n_elev = len(elevations)
    total_rays = n_azim * n_elev
    ntheta = len(theta_grid_deg)
    nz = len(z_grid)
    nr = len(r_grid)

    p_field = np.zeros((ntheta, nz, nr), dtype=np.complex128)
    if total_rays == 0:
        return p_field, np.full(1, -1, dtype=np.int64)

    c_src = _evaluate_source_sound_speed_3d(
        x_0, y_0, z_0, ssp_type, z_arr, c_arr, c_coeffs,
        ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c,
        water_z, water_c, water_coefficients,
    )

    chunks = n_chunks
    if chunks < 1:
        chunks = 1
    if chunks > total_rays:
        chunks = total_rays

    local_p = np.zeros((chunks, ntheta, nz, nr), dtype=np.complex128)
    err_ray_idx = np.full(chunks, -1, dtype=np.int64)
    determinant_limit = np.sqrt(np.finfo(np.float64).max / 2.0)

    for chunk_idx in prange(chunks):
        chunk_buf = local_p[chunk_idx]
        x_ws = np.empty(max_steps + 1, dtype=np.float64)
        y_ws = np.empty(max_steps + 1, dtype=np.float64)
        z_ws = np.empty(max_steps + 1, dtype=np.float64)
        q11_ws = np.empty(max_steps + 1, dtype=np.complex128)
        q12_ws = np.empty(max_steps + 1, dtype=np.complex128)
        q21_ws = np.empty(max_steps + 1, dtype=np.complex128)
        q22_ws = np.empty(max_steps + 1, dtype=np.complex128)
        amp_ws = np.empty(max_steps + 1, dtype=np.complex128)
        phase_ws = np.empty(max_steps + 1, dtype=np.float64)
        tau_ws = np.empty(max_steps + 1, dtype=np.complex128)
        kmah_ws = np.empty(max_steps + 1, dtype=np.float64)
        c_ws = np.empty(max_steps + 1, dtype=np.float64)
        phi_ws = np.empty(max_steps + 1, dtype=np.float64)
        top_bnc_ws = np.empty(max_steps + 1, dtype=np.int64)
        bot_bnc_ws = np.empty(max_steps + 1, dtype=np.int64)
        workspace = (
            x_ws, y_ws, z_ws,
            q11_ws, q12_ws, q21_ws, q22_ws,
            amp_ws, phase_ws, tau_ws, kmah_ws, c_ws, phi_ws,
            top_bnc_ws, bot_bnc_ws,
        )
        terminal = np.zeros((2, 9), dtype=np.complex128)
        terminal_reordered = np.zeros((2, 9), dtype=np.complex128)

        for ray_idx in range(chunk_idx, total_rays, chunks):
            azim_idx = ray_idx // n_elev
            elev_idx = ray_idx - azim_idx * n_elev
            azim = azimuths[azim_idx]
            elev = elevations[elev_idx]

            for r_i in range(2):
                for c_i in range(9):
                    terminal[r_i, c_i] = 0.0j

            (
                x_p, y_p, z_p,
                q11_p, q12_p, q21_p, q22_p,
                amp_p, _phase_p, tau_p, kmah_p, c_p, phi_p,
                _top_p, _bot_p,
                n_pts, _n_top, _n_bot,
            ) = trace_single_ray_3d(
                x_0=x_0, y_0=y_0, z_0=z_0,
                alpha_elev_deg=elev, alpha_azim_deg=azim,
                h=h,
                z_surface=z_surface,
                ati_x=ati_x, ati_y=ati_y, ati_z=ati_z,
                bty_x=bty_x, bty_y=bty_y, bty_z=bty_z, z_bottom_flat=z_bottom_flat,
                ati_curvilinear=ati_curvilinear,
                bty_curvilinear=bty_curvilinear,
                bty_province_indices=bty_province_indices,
                bty_province_cp=bty_province_cp,
                bty_province_cs=bty_province_cs,
                bty_province_rho=bty_province_rho,
                bty_province_alpha=bty_province_alpha,
                bty_province_alpha_s=bty_province_alpha_s,
                bty_province_grain_speed_ratio=bty_province_grain_speed_ratio,
                bty_province_grain_density=bty_province_grain_density,
                bty_province_grain_loss_parameter=bty_province_grain_loss_parameter,
                surf_rho=surf_rho, surf_c=surf_c, surf_c_s=surf_c_s,
                surf_alpha=surf_alpha, surf_alpha_s=surf_alpha_s,
                bot_rho=bot_rho, bot_c=bot_c, bot_c_s=bot_c_s,
                bot_alpha=bot_alpha, bot_alpha_s=bot_alpha_s,
                bot_grain_speed_ratio=bot_grain_speed_ratio,
                bot_grain_loss_parameter=bot_grain_loss_parameter,
                ati_media_r=ati_media_r,
                ati_geo_cp=ati_geo_cp,
                ati_geo_cs=ati_geo_cs,
                ati_geo_rho=ati_geo_rho,
                ati_geo_alpha=ati_geo_alpha,
                ati_geo_alpha_s=ati_geo_alpha_s,
                bty_media_r=bty_media_r,
                bty_geo_cp=bty_geo_cp,
                bty_geo_cs=bty_geo_cs,
                bty_geo_rho=bty_geo_rho,
                bty_geo_alpha=bty_geo_alpha,
                bty_geo_alpha_s=bty_geo_alpha_s,
                surface_refl_angles=surface_refl_angles,
                surface_refl_amp=surface_refl_amp,
                surface_refl_phase=surface_refl_phase,
                bottom_refl_angles=bottom_refl_angles,
                bottom_refl_amp=bottom_refl_amp,
                bottom_refl_phase=bottom_refl_phase,
                r_max=r_max,
                box_x=box_x, box_y=box_y, box_z=box_z,
                ssp_type=ssp_type,
                z_arr=z_arr, c_arr=c_arr, c_coeffs=c_coeffs,
                ssp3d_x=ssp3d_x, ssp3d_y=ssp3d_y, ssp3d_z=ssp3d_z, ssp3d_c=ssp3d_c,
                max_steps=max_steps,
                water_z=water_z, water_c=water_c, water_coefficients=water_coefficients,
                terminal_derivatives=terminal,
                water_density=water_density,
                workspace=workspace,
            )

            diverged = False
            for k in range(n_pts):
                v1 = q11_p[k]
                v2 = q12_p[k]
                v3 = q21_p[k]
                v4 = q22_p[k]
                if (
                    not np.isfinite(v1.real) or not np.isfinite(v1.imag) or abs(v1) > determinant_limit
                    or not np.isfinite(v2.real) or not np.isfinite(v2.imag) or abs(v2) > determinant_limit
                    or not np.isfinite(v3.real) or not np.isfinite(v3.imag) or abs(v3) > determinant_limit
                    or not np.isfinite(v4.real) or not np.isfinite(v4.imag) or abs(v4) > determinant_limit
                ):
                    diverged = True
                    break
            if diverged:
                err_ray_idx[chunk_idx] = ray_idx
                break

            launch_amplitude = elevation_amplitudes[elev_idx]
            if semicoherent:
                c_source = c_p[0]
                lloyd_factor = np.sqrt(2.0) * abs(
                    np.sin(2.0 * np.pi * freq / c_source * z_0 * np.sin(np.radians(elev)))
                )
                launch_amplitude *= lloyd_factor
            for k in range(n_pts):
                amp_p[k] *= launch_amplitude

            # Match PyBellhop3D.run_ray_tracing / run_beam_tracing column order:
            # swap q12/q21 (indices 2 and 3) in terminal_derivatives and in Q arguments.
            for r_i in range(2):
                terminal_reordered[r_i, 0] = terminal[r_i, 0]
                terminal_reordered[r_i, 1] = terminal[r_i, 1]
                terminal_reordered[r_i, 2] = terminal[r_i, 3]
                terminal_reordered[r_i, 3] = terminal[r_i, 2]
                terminal_reordered[r_i, 4] = terminal[r_i, 4]
                terminal_reordered[r_i, 5] = terminal[r_i, 5]
                terminal_reordered[r_i, 6] = terminal[r_i, 6]
                terminal_reordered[r_i, 7] = terminal[r_i, 7]
                terminal_reordered[r_i, 8] = terminal[r_i, 8]

            _accumulate_single_ray_receiver_grid_3d(
                chunk_buf,
                theta_grid_deg, r_grid, z_grid,
                x_p, y_p, z_p,
                q11_p, q21_p, q12_p, q22_p,
                amp_p, tau_p, kmah_p,
                c_p, phi_p,
                n_pts, elev,
                freq, c_src,
                x_0, y_0,
                d_azim, d_elev,
                incoherent,
                terminal_reordered,
            )

    for chunk_idx in range(chunks):
        for itheta in range(ntheta):
            for iz in range(nz):
                for ir in range(nr):
                    p_field[itheta, iz, ir] += local_p[chunk_idx, itheta, iz, ir]

    return p_field, err_ray_idx
