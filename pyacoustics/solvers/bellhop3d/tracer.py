import numpy as np
from numba import njit
from .domain import finite_domain_limits, domain_predictor_step, domain_accepted_step, domain_endpoint
from .contacts import reflection_predictor_step, reflection_accepted_step
from pyacoustics.solvers.bellhop3d.step import (
    initialize_ray_3d, step3d_dynamic, evaluate_ssp_3d, ray_rhs_3d,
    euler_midpoint_3d, finish_step_3d, normal_curvature_3d,
)
from pyacoustics.solvers.bellhop3d.boundary import (
    apply_reflection_curvature_correction,
    apply_ssp_interface_curvature_correction_3d,
    check_boundary_3d,
    get_bathymetry_3d_curvature,
    get_bathymetry_3d_z,
    get_bathymetry_3d_reflection_normal,
    reduce_step_3d,
    reflect_ray_3d,
)
from pyacoustics.environment import evaluate_hexahedral_ssp_3d, evaluate_linear_ssp, evaluate_spline_ssp, evaluate_n2linear_ssp
from pyacoustics.solvers.bellhop3d.water import water_medium_3d, require_finite_dynamic_3d

MAX_STEPS = 100000

@njit(fastmath=True)
def _media_index_3d(r: float, media_r: np.ndarray, n_media: int) -> int:
    """Return the AT-style profile segment index for range-dependent boundary media."""
    if n_media <= 1 or len(media_r) == 0:
        return 0
    idx = int(np.searchsorted(media_r, r, side="right") - 1)
    if idx < 0:
        return 0
    if idx >= n_media:
        return n_media - 1
    return idx


@njit(fastmath=True)
def _province_index_3d(
    x: float, y: float, x_grid: np.ndarray, y_grid: np.ndarray, province_indices: np.ndarray
) -> int:
    """Return the AT lower-left cell province index for a 3D bottom point."""

    ix = int(np.searchsorted(x_grid, x, side="right") - 1)
    iy = int(np.searchsorted(y_grid, y, side="right") - 1)
    if ix < 0:
        ix = 0
    elif ix >= len(x_grid) - 1:
        ix = len(x_grid) - 2
    if iy < 0:
        iy = 0
    elif iy >= len(y_grid) - 1:
        iy = len(y_grid) - 2
    return int(province_indices[iy, ix] - 1)

@njit(fastmath=True)
def trace_single_ray_3d(
    x_0: float, y_0: float, z_0: float,
    alpha_elev_deg: float, alpha_azim_deg: float,
    h: float,
    z_surface: float, ati_x: np.ndarray, ati_y: np.ndarray, ati_z: np.ndarray,
    bty_x: np.ndarray, bty_y: np.ndarray, bty_z: np.ndarray, z_bottom_flat: float,
    ati_curvilinear: bool, bty_curvilinear: bool,
    bty_province_indices: np.ndarray, bty_province_cp: np.ndarray, bty_province_cs: np.ndarray,
    bty_province_rho: np.ndarray, bty_province_alpha: np.ndarray, bty_province_alpha_s: np.ndarray,
    bty_province_grain_speed_ratio: np.ndarray, bty_province_grain_density: np.ndarray,
    bty_province_grain_loss_parameter: np.ndarray,
    surf_rho: float, surf_c: float, surf_c_s: float, surf_alpha: float, surf_alpha_s: float,
    bot_rho: float, bot_c: float, bot_c_s: float, bot_alpha: float, bot_alpha_s: float,
    bot_grain_speed_ratio: float, bot_grain_loss_parameter: float,
    ati_media_r: np.ndarray, ati_geo_cp: np.ndarray, ati_geo_cs: np.ndarray,
    ati_geo_rho: np.ndarray, ati_geo_alpha: np.ndarray, ati_geo_alpha_s: np.ndarray,
    bty_media_r: np.ndarray, bty_geo_cp: np.ndarray, bty_geo_cs: np.ndarray,
    bty_geo_rho: np.ndarray, bty_geo_alpha: np.ndarray, bty_geo_alpha_s: np.ndarray,
    surface_refl_angles: np.ndarray, surface_refl_amp: np.ndarray, surface_refl_phase: np.ndarray,
    bottom_refl_angles: np.ndarray, bottom_refl_amp: np.ndarray, bottom_refl_phase: np.ndarray,
    r_max: float,
    box_x: float, box_y: float, box_z: float,
    ssp_type: int, z_arr: np.ndarray, c_arr: np.ndarray, c_coeffs: np.ndarray,
    ssp3d_x: np.ndarray, ssp3d_y: np.ndarray, ssp3d_z: np.ndarray, ssp3d_c: np.ndarray,
    max_steps: int,
    water_z=None, water_c=None, water_coefficients=None,
    terminal_derivatives=None,
    water_density=1.0,
    workspace=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:

    domain_limits=finite_domain_limits(x_0,y_0,box_x,box_y,box_z,
        bty_x,bty_y,ati_x,ati_y,ssp3d_x,ssp3d_y,ssp_type==3)
    # Validate support before evaluating a clipped/interpolated source medium.
    if (x_0<domain_limits[0,0] or x_0>domain_limits[0,1] or
        y_0<domain_limits[1,0] or y_0>domain_limits[1,1] or
        z_0<domain_limits[2,0] or z_0>domain_limits[2,1]):
        raise ValueError("Bellhop3D source is outside finite support")


    if workspace is None:
        x_path = np.empty(max_steps + 1, dtype=np.float64)
        y_path = np.empty(max_steps + 1, dtype=np.float64)
        z_path = np.empty(max_steps + 1, dtype=np.float64)
        q11_path = np.empty(max_steps + 1, dtype=np.complex128)
        q12_path = np.empty(max_steps + 1, dtype=np.complex128)
        q21_path = np.empty(max_steps + 1, dtype=np.complex128)
        q22_path = np.empty(max_steps + 1, dtype=np.complex128)
        amp_path = np.empty(max_steps + 1, dtype=np.complex128)
        phase_path = np.empty(max_steps + 1, dtype=np.float64)
        tau_path = np.empty(max_steps + 1, dtype=np.complex128)
        kmah_path = np.empty(max_steps + 1, dtype=np.float64)
        c_path = np.empty(max_steps + 1, dtype=np.float64)
        phi_path = np.empty(max_steps + 1, dtype=np.float64)
        top_bounce_path = np.empty(max_steps + 1, dtype=np.int64)
        bottom_bounce_path = np.empty(max_steps + 1, dtype=np.int64)
    else:
        (
            x_path, y_path, z_path,
            q11_path, q12_path, q21_path, q22_path,
            amp_path, phase_path, tau_path, kmah_path, c_path, phi_path,
            top_bounce_path, bottom_bounce_path,
        ) = workspace


    if ssp_type == 0:
        c_0, _, _ = evaluate_linear_ssp(z_0, z_arr, c_arr)
    elif ssp_type == 1:
        c_0, _, _ = evaluate_spline_ssp(z_0, z_arr, c_coeffs)
    elif ssp_type == 2:
        c_0, _, _ = evaluate_n2linear_ssp(z_0, z_arr, c_arr)
    else:
        c_0, _, _, _, _ = evaluate_hexahedral_ssp_3d(x_0, y_0, z_0, ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)

    if water_z is not None:
        initial_medium = evaluate_ssp_3d(x_0, y_0, z_0, ssp_type, z_arr, c_arr, c_coeffs,
                                         ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
        initial_medium, _ = water_medium_3d(z_0, ssp_type, initial_medium, water_z, water_c, water_coefficients)
        c_0 = initial_medium[0]
    x, y, z, xi, eta, zeta, tau = initialize_ray_3d(x_0, y_0, z_0, alpha_elev_deg, alpha_azim_deg, c_0)
    tau = complex(tau)
    phi = 0.0

    # Initialize 3D point source Dynamic Ray Tracing matrices
    # Our normalization: slowness-based P => q grows like s (meters). p11=p22=1/c_0.
    q11, q12, q21, q22 = 0j, 0j, 0j, 0j
    p11 = 1.0 / c_0 + 0j
    p22 = 1.0 / c_0 + 0j   # symmetric: remove cos(elev) coupling
    p12, p21 = 0j, 0j

    x_path[0] = x
    y_path[0] = y
    z_path[0] = z
    q11_path[0] = q11
    q12_path[0] = q12
    q21_path[0] = q21
    q22_path[0] = q22
    amp_path[0] = 1.0
    phase_path[0] = 0.0
    tau_path[0] = 0.0
    kmah_path[0] = 0.0
    c_path[0] = c_0
    phi_path[0] = phi
    top_bounce_path[0] = 0
    bottom_bounce_path[0] = 0

    n_points = 1
    n_top_bounces = 0
    n_bottom_bounces = 0

    for step_i in range(max_steps):
        state = (x, y, z, xi, eta, zeta, tau, phi)
        medium0 = evaluate_ssp_3d(x, y, z, ssp_type, z_arr, c_arr, c_coeffs,
                                  ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
        cimag0 = 0.
        if water_z is not None:
            medium0, cimag0 = water_medium_3d(z, ssp_type, medium0, water_z, water_c, water_coefficients)
        rhs0 = ray_rhs_3d(state, medium0)
        initial_p=(p11,p12,p21,p22)
        depth_grid = ssp3d_z if ssp_type == 3 else z_arr
        predictor_h = reduce_step_3d(
            x, y, z, rhs0[0], rhs0[1], rhs0[2], h, h,
            z_surface, ati_x, ati_y, ati_z, bty_x, bty_y, bty_z, z_bottom_flat,
            ssp3d_x, ssp3d_y, depth_grid, ssp_type == 3,
            x_0, y_0, box_x, box_y, box_z,
        )
        domain_position=(x,y,z)
        predictor_h=domain_predictor_step(domain_position,rhs0,predictor_h,domain_limits)
        if predictor_h<=0.:
            break
        predictor_h, initial_contact = reflection_predictor_step(domain_position, rhs0, predictor_h,
            z_surface, ati_x, ati_y, ati_z, z_bottom_flat, bty_x, bty_y, bty_z)
        if initial_contact != 0:
            mid, medium1, cimag1, rhs1 = state, medium0, cimag0, rhs0
        else:
            mid = euler_midpoint_3d(state, rhs0, predictor_h)
            medium1 = evaluate_ssp_3d(mid[0], mid[1], mid[2], ssp_type, z_arr, c_arr, c_coeffs,
                                      ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
            cimag1 = 0.
            if water_z is not None:
                medium1, cimag1 = water_medium_3d(mid[2], ssp_type, medium1, water_z, water_c, water_coefficients)
            rhs1 = ray_rhs_3d(mid, medium1)
        h_eff = reduce_step_3d(
            x, y, z, rhs1[0], rhs1[1], rhs1[2], predictor_h, h,
            z_surface, ati_x, ati_y, ati_z, bty_x, bty_y, bty_z, z_bottom_flat,
            ssp3d_x, ssp3d_y, depth_grid, ssp_type == 3,
            x_0, y_0, box_x, box_y, box_z,
        )
        h_eff=min(h_eff,predictor_h)
        h_eff,domain_axis,domain_face=domain_accepted_step(domain_position,rhs0,rhs1,predictor_h,h_eff,domain_limits)
        if h_eff<=0.:
            break
        h_eff, solved_contact = reflection_accepted_step(domain_position, rhs0, rhs1, predictor_h, h_eff,
            z_surface, ati_x, ati_y, ati_z, z_bottom_flat, bty_x, bty_y, bty_z)
        if h_eff <= 0. and solved_contact == 0:
            break
        x_new, y_new, z_new, xi_new, eta_new, zeta_new, tau_new, phi_new = finish_step_3d(
            state, rhs0, rhs1, predictor_h, h_eff,
        )
        endpoint=domain_endpoint((x_new,y_new,z_new),domain_limits,domain_axis,domain_face)
        x_new,y_new,z_new=endpoint[0],endpoint[1],endpoint[2]
        hw1 = h_eff*h_eff/predictor_h
        hw0 = h_eff-hw1
        tau_new = tau + hw0/complex(medium0[0], cimag0) + hw1/complex(medium1[0], cimag1)
        cnn0 = normal_curvature_3d(state, medium0)
        cnn1 = normal_curvature_3d(mid, medium1)
        q11, q12, q21, q22, p11, p12, p21, p22 = step3d_dynamic(
            h_eff, medium0[0],
            q11, q12, q21, q22, p11, p12, p21, p22,
            cnn0[0], cnn0[1], cnn0[2], cnn0[3], predictor_h,
            (medium1[0], cnn1[0], cnn1[1], cnn1[2], cnn1[3]),
        )

        if terminal_derivatives is not None:
            r0=np.hypot(x-x_0,y-y_0);r1=np.hypot(x_new-x_0,y_new-y_0)
            length2=(x_new-x)**2+(y_new-y)**2+(z_new-z)**2
            if length2>1e-20 and abs(r1-r0)>1e-10:
                end_medium=evaluate_ssp_3d(x_new,y_new,z_new,ssp_type,z_arr,c_arr,c_coeffs,
                    ssp3d_x,ssp3d_y,ssp3d_z,ssp3d_c)
                end_imag=0.
                if water_z is not None:
                    end_medium,end_imag=water_medium_3d(z_new,ssp_type,end_medium,water_z,water_c,water_coefficients)
                speed0=np.sqrt(rhs0[0]**2+rhs0[1]**2+rhs0[2]**2)
                speed1=end_medium[0]*np.sqrt(xi_new**2+eta_new**2+zeta_new**2)
                terminal_derivatives[0,0]=1./complex(medium0[0],cimag0)/speed0
                terminal_derivatives[1,0]=1./complex(end_medium[0],end_imag)/speed1
                end_p=(p11,p12,p21,p22)
                for component in range(4):
                    terminal_derivatives[0,component+1]=medium0[0]*initial_p[component]/speed0
                    terminal_derivatives[1,component+1]=end_medium[0]*end_p[component]/speed1
                terminal_derivatives[0,5]=n_points-1
                terminal_derivatives[1,5]=n_points
                for axis in range(3):terminal_derivatives[0,axis+6]=rhs0[axis]/speed0
                terminal_derivatives[1,6]=end_medium[0]*xi_new/speed1
                terminal_derivatives[1,7]=end_medium[0]*eta_new/speed1
                terminal_derivatives[1,8]=end_medium[0]*zeta_new/speed1

        # Match AT's gradient-jump correction on the endpoint's SSP cell.
        if ssp_type == 0 or ssp_type == 2 or ssp_type == 3:
            nx, ny, nz = 0.0, 0.0, 0.0
            iz0 = max(0, min(np.searchsorted(depth_grid, z) - 1, len(depth_grid) - 2))
            iz2 = max(0, min(np.searchsorted(depth_grid, z_new) - 1, len(depth_grid) - 2))
            if iz0 != iz2:
                nz = -np.sign(zeta_new)
            elif ssp_type == 3:
                ix0 = max(0, min(np.searchsorted(ssp3d_x, x) - 1, len(ssp3d_x) - 2))
                ix2 = max(0, min(np.searchsorted(ssp3d_x, x_new) - 1, len(ssp3d_x) - 2))
                iy0 = max(0, min(np.searchsorted(ssp3d_y, y) - 1, len(ssp3d_y) - 2))
                iy2 = max(0, min(np.searchsorted(ssp3d_y, y_new) - 1, len(ssp3d_y) - 2))
                if ix0 != ix2:
                    nx = -np.sign(xi_new)
                elif iy0 != iy2:
                    ny = -np.sign(eta_new)
            if nx != 0.0 or ny != 0.0 or nz != 0.0:
                medium2 = evaluate_ssp_3d(x_new, y_new, z_new, ssp_type, z_arr, c_arr, c_coeffs,
                                          ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
                if water_z is not None:
                    medium2, _ = water_medium_3d(z_new, ssp_type, medium2, water_z, water_c, water_coefficients)
                p11, p12, p21, p22 = apply_ssp_interface_curvature_correction_3d(
                    p11, p12, p21, p22, q11, q12, q21, q22,
                    xi_new, eta_new, zeta_new, medium2[0], nx, ny, nz,
                    medium2[1] - medium0[1], medium2[2] - medium0[2], medium2[3] - medium0[3],
                    phi_new,
                )

        require_finite_dynamic_3d(q11, q12, q21, q22, p11, p12, p21, p22, x_new, y_new, z_new)

        # Recalculate hit with effective step
        hit, z_b_local, dz_dx, dz_dy = check_boundary_3d(
            x, y, z, x_new, y_new, z_new,
            z_surface, ati_x, ati_y, ati_z, bty_x, bty_y, bty_z, z_bottom_flat
        )

        if solved_contact != 0:
            hit = solved_contact
            if hit == 1:
                if len(ati_x) > 0:
                    contact_depth, dz_dx, dz_dy = get_bathymetry_3d_z(x_new, y_new, ati_x, ati_y, ati_z)
                else:
                    contact_depth, dz_dx, dz_dy = z_surface, 0., 0.
            else:
                contact_depth = z_b_local
            tolerance = 8. * np.spacing(max(abs(z), abs(z_new), abs(contact_depth), 1.))
            if abs(z_new - contact_depth) > tolerance:
                raise FloatingPointError("Physical reflection root does not lie on the boundary")
            z_new = contact_depth

        if hit != 0:
            contact_depth=z_b_local
            if hit==1:
                contact_depth=z_surface
                if len(ati_x)>0:contact_depth=get_bathymetry_3d_z(x_new,y_new,ati_x,ati_y,ati_z)[0]
            precision=8.*np.spacing(max(abs(z_new),abs(contact_depth),1.))
            if abs(z_new-contact_depth)<=precision:z_new=contact_depth
            x_path[n_points] = x_new
            y_path[n_points] = y_new
            z_path[n_points] = z_new
            q11_path[n_points] = q11
            q12_path[n_points] = q12
            q21_path[n_points] = q21
            q22_path[n_points] = q22
            tau_path[n_points] = tau_new
            kmah_path[n_points] = kmah_path[n_points-1]
            phase_path[n_points] = phase_path[n_points - 1]
            phi_path[n_points] = phi_new
            top_bounce_path[n_points] = n_top_bounces
            bottom_bounce_path[n_points] = n_bottom_bounces
            amp_path[n_points] = amp_path[n_points - 1]

            if ssp_type == 0:
                c_bnd, dc_dz_bnd, _ = evaluate_linear_ssp(z_new, z_arr, c_arr)
                dc_dx_bnd, dc_dy_bnd = 0.0, 0.0
            elif ssp_type == 1:
                c_bnd, dc_dz_bnd, _ = evaluate_spline_ssp(z_new, z_arr, c_coeffs)
                dc_dx_bnd, dc_dy_bnd = 0.0, 0.0
            elif ssp_type == 2:
                c_bnd, dc_dz_bnd, _ = evaluate_n2linear_ssp(z_new, z_arr, c_arr)
                dc_dx_bnd, dc_dy_bnd = 0.0, 0.0
            else:
                c_bnd, dc_dx_bnd, dc_dy_bnd, dc_dz_bnd, _ = evaluate_hexahedral_ssp_3d(
                    x_new, y_new, z_new, ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c
                )

            if water_z is not None:
                boundary_medium, _ = water_medium_3d(z_new, ssp_type, (c_bnd, dc_dx_bnd, dc_dy_bnd, dc_dz_bnd, 0.),
                                                     water_z, water_c, water_coefficients)
                c_bnd, dc_dx_bnd, dc_dy_bnd, dc_dz_bnd, _ = boundary_medium
            c_path[n_points] = c_bnd

            # Keep the incident state at the contact before changing amplitude,
            # phase or bounce ownership. The next zero-length record is the
            # outgoing side, as in AT Reflect3D. Incoming segments must not
            # consume an outgoing reflection coefficient prematurely.
            # Arrays have one spare slot for this pair when the incident
            # record reaches max_steps - 1; the next loop then terminates.
            incoming_index = n_points
            n_points += 1
            x_path[n_points] = x_new
            y_path[n_points] = y_new
            z_path[n_points] = z_new
            q11_path[n_points] = q11
            q12_path[n_points] = q12
            q21_path[n_points] = q21
            q22_path[n_points] = q22
            tau_path[n_points] = tau_new
            kmah_path[n_points] = kmah_path[incoming_index]
            phase_path[n_points] = phase_path[incoming_index]
            phi_path[n_points] = phi_new
            c_path[n_points] = c_bnd
            if hit == 1:
                n_top_bounces += 1
            else:
                n_bottom_bounces += 1
            top_bounce_path[n_points] = n_top_bounces
            bottom_bounce_path[n_points] = n_bottom_bounces

            if hit == 1:
                z_xx, z_xy, z_yy = get_bathymetry_3d_curvature(
                    x_new, y_new, ati_x, ati_y, ati_z, ati_curvilinear
                )
                normal_x, normal_y, normal_z = get_bathymetry_3d_reflection_normal(
                    x_new, y_new, ati_x, ati_y, ati_z, dz_dx, dz_dy, ati_curvilinear
                )
            else:
                z_xx, z_xy, z_yy = get_bathymetry_3d_curvature(
                    x_new, y_new, bty_x, bty_y, bty_z, bty_curvilinear
                )
                normal_x, normal_y, normal_z = get_bathymetry_3d_reflection_normal(
                    x_new, y_new, bty_x, bty_y, bty_z, dz_dx, dz_dy, bty_curvilinear
                )

            refl_rho = bot_rho
            refl_c = bot_c
            refl_c_s = bot_c_s
            refl_alpha = bot_alpha
            refl_alpha_s = bot_alpha_s
            refl_grain_speed_ratio = bot_grain_speed_ratio
            refl_grain_loss_parameter = bot_grain_loss_parameter
            if hit == 1:
                refl_rho = surf_rho
                refl_c = surf_c
                refl_c_s = surf_c_s
                refl_alpha = surf_alpha
                refl_alpha_s = surf_alpha_s
                refl_grain_speed_ratio = 0.0
                refl_grain_loss_parameter = 0.0
                if len(ati_geo_cp) > 0:
                    media_idx = _media_index_3d(np.sqrt(x_new * x_new + y_new * y_new), ati_media_r, len(ati_geo_cp))
                    refl_c = ati_geo_cp[media_idx]
                    refl_c_s = ati_geo_cs[media_idx]
                    refl_rho = ati_geo_rho[media_idx]
                    refl_alpha = ati_geo_alpha[media_idx]
                    refl_alpha_s = ati_geo_alpha_s[media_idx]
            elif len(bty_province_cp) > 0:
                province_index = _province_index_3d(x_new, y_new, bty_x, bty_y, bty_province_indices)
                refl_c = bty_province_cp[province_index]
                refl_c_s = bty_province_cs[province_index]
                refl_rho = bty_province_rho[province_index]
                refl_alpha = bty_province_alpha[province_index]
                refl_alpha_s = bty_province_alpha_s[province_index]
            elif len(bty_province_grain_speed_ratio) > 0:
                province_index = _province_index_3d(x_new, y_new, bty_x, bty_y, bty_province_indices)
                refl_rho = bty_province_grain_density[province_index]
                refl_grain_speed_ratio = bty_province_grain_speed_ratio[province_index]
                refl_grain_loss_parameter = bty_province_grain_loss_parameter[province_index]
            elif len(bty_geo_cp) > 0:
                media_idx = _media_index_3d(np.sqrt(x_new * x_new + y_new * y_new), bty_media_r, len(bty_geo_cp))
                refl_c = bty_geo_cp[media_idx]
                refl_c_s = bty_geo_cs[media_idx]
                refl_rho = bty_geo_rho[media_idx]
                refl_alpha = bty_geo_alpha[media_idx]
                refl_alpha_s = bty_geo_alpha_s[media_idx]

            xi_in, eta_in, zeta_in = xi_new, eta_new, zeta_new
            xi_new, eta_new, zeta_new, R = reflect_ray_3d(
                xi_new, eta_new, zeta_new,
                hit, dz_dx, dz_dy,
                refl_rho, refl_c, refl_c_s, refl_alpha, refl_alpha_s,
                c_bnd,
                surface_refl_angles, surface_refl_amp, surface_refl_phase,
                bottom_refl_angles, bottom_refl_amp, bottom_refl_phase,
                refl_rho, refl_c, refl_c_s, refl_alpha, refl_alpha_s,
                refl_grain_speed_ratio, refl_grain_loss_parameter,
                normal_x, normal_y, normal_z,
                water_density,
            )
            p11, p12, p21, p22 = apply_reflection_curvature_correction(
                p11, p12, p21, p22,
                q11, q12, q21, q22,
                xi_in, eta_in, zeta_in,
                xi_new, eta_new, zeta_new,
                hit, dz_dx, dz_dy, z_xx, z_xy, z_yy, c_bnd,
                dc_dx_bnd, dc_dy_bnd, dc_dz_bnd,
                normal_x, normal_y, normal_z,
                phi_new,
            )
            require_finite_dynamic_3d(q11, q12, q21, q22, p11, p12, p21, p22, x_new, y_new, z_new)

            amp_path[n_points] = amp_path[incoming_index] * R
            phase_path[n_points] = phase_path[n_points] + np.angle(R)
            n_points += 1

            x, y, z = x_new, y_new, z_new
            xi, eta, zeta = xi_new, eta_new, zeta_new
            tau = tau_new
            phi = phi_new
        else:
            x_path[n_points] = x_new
            y_path[n_points] = y_new
            z_path[n_points] = z_new
            q11_path[n_points] = q11
            q12_path[n_points] = q12
            q21_path[n_points] = q21
            q22_path[n_points] = q22
            amp_path[n_points] = amp_path[n_points - 1]
            phase_path[n_points] = phase_path[n_points - 1]
            tau_path[n_points] = tau_new
            kmah_path[n_points] = kmah_path[n_points-1]
            phi_path[n_points] = phi_new
            top_bounce_path[n_points] = n_top_bounces
            bottom_bounce_path[n_points] = n_bottom_bounces

            if ssp_type == 0:
                c_now, _, _ = evaluate_linear_ssp(z_new, z_arr, c_arr)
            elif ssp_type == 1:
                c_now, _, _ = evaluate_spline_ssp(z_new, z_arr, c_coeffs)
            elif ssp_type == 2:
                c_now, _, _ = evaluate_n2linear_ssp(z_new, z_arr, c_arr)
            else:
                c_now, _, _, _, _ = evaluate_hexahedral_ssp_3d(
                    x_new, y_new, z_new, ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c
                )
            if water_z is not None:
                endpoint_medium, _ = water_medium_3d(z_new, ssp_type, (c_now, 0., 0., 0., 0.),
                                                     water_z, water_c, water_coefficients)
                c_now = endpoint_medium[0]
            c_path[n_points] = c_now

            n_points += 1
            x, y, z = x_new, y_new, z_new
            xi, eta, zeta = xi_new, eta_new, zeta_new
            tau = tau_new
            phi = phi_new

        # AT traces to the configured Cartesian box. A receiver-range cutoff
        # here would remove rays that turn outside the receiver grid and return.
        if abs(x - x_0) >= box_x or abs(y - y_0) >= box_y or abs(z) >= box_z:
            break
        # The Cartesian box may extend beyond the supplied SSP/boundary grids.
        # Land on their outer edge and stop instead of extending clipped media.
        escaped = False
        current_c=c_path[n_points-1]
        for gx,gy in ((bty_x,bty_y),(ati_x,ati_y)):
            if len(gx)>1 and len(gy)>1:
                if (x<=gx[0] and x+h*current_c*xi<gx[0]) or (x>=gx[-1] and x+h*current_c*xi>gx[-1]) or (y<=gy[0] and y+h*current_c*eta<gy[0]) or (y>=gy[-1] and y+h*current_c*eta>gy[-1]):
                    escaped = True
        if ssp_type==3:
            if (x<=ssp3d_x[0] and x+h*current_c*xi<ssp3d_x[0]) or (x>=ssp3d_x[-1] and x+h*current_c*xi>ssp3d_x[-1]) or (y<=ssp3d_y[0] and y+h*current_c*eta<ssp3d_y[0]) or (y>=ssp3d_y[-1] and y+h*current_c*eta>ssp3d_y[-1]):
                escaped = True
        if escaped:
            break
        if n_points >= max_steps:
            break

    return (
        x_path, y_path, z_path,
        q11_path, q12_path, q21_path, q22_path,
        amp_path, phase_path, tau_path, kmah_path, c_path, phi_path,
        top_bounce_path, bottom_bounce_path,
        n_points, n_top_bounces, n_bottom_bounces,
    )
