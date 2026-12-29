import numpy as np
from numba import njit

@njit(fastmath=True)
def get_reflection_coef(
    grazing_angle: float,
    rho1: float, c1: float,
    rho2: float, c2: float, alpha_dB_lambda: float
) -> complex:
    if c2 < 0.0:
        return 1.0 + 0.0j
    if c2 <= 0.0:
        return -1.0 + 0.0j
        
    v_mag = 1.0 / c1
    kz1_over_w = np.sin(grazing_angle) * v_mag
    
    alpha_nep = alpha_dB_lambda / 8.6858896
    alpha_factor = alpha_nep / (2.0 * np.pi)
    c2_complex = c2 / (1.0 + 1j * alpha_factor)
    
    radicand = (1.0 / c2_complex)**2 - (v_mag * np.cos(grazing_angle))**2
    kz2_over_w = np.sqrt(radicand + 0j)
        
    num = rho2 * kz1_over_w - rho1 * kz2_over_w
    den = rho2 * kz1_over_w + rho1 * kz2_over_w
    
    if abs(den) < 1e-30:
        return 1.0 + 0.0j
    return num / den


@njit(fastmath=True)
def get_reflection_coef_at(
    th: float,
    tg: float,
    rho1: float,
    c1: float,
    rho2: float,
    c2: float,
    c_s2: float,
    alpha_dB_lambda: float,
    alpha_s_dB_lambda: float,
) -> complex:
    """AT Bellhop-style fluid/elastic half-space reflection coefficient."""
    if c2 < 0.0:
        return 1.0 + 0.0j
    if c2 <= 0.0:
        return -1.0 + 0.0j

    i_unit = 1j
    alpha_p_nep = alpha_dB_lambda / 8.6858896
    alpha_p_factor = alpha_p_nep / (2.0 * np.pi)
    c2_complex = c2 * (1.0 + i_unit * alpha_p_factor)

    if c_s2 > 0.0:
        alpha_s_nep = alpha_s_dB_lambda / 8.6858896
        alpha_s_factor = alpha_s_nep / (2.0 * np.pi)
        cs_complex = c_s2 * (1.0 + i_unit * alpha_s_factor)
    else:
        cs_complex = 0.0 + 0.0j
    return get_reflection_coef_at_complex(th, tg, rho1, c1, rho2, c2_complex, cs_complex)


@njit(fastmath=True)
def get_reflection_coef_at_complex(
    th: float,
    tg: float,
    rho1: float,
    c1: float,
    rho2: float,
    c2_complex: complex,
    cs_complex: complex,
) -> complex:
    """AT-style half-space reflection from already complex material speeds."""
    if np.real(c2_complex) < 0.0:
        return 1.0 + 0.0j
    if abs(c2_complex) <= 0.0:
        return -1.0 + 0.0j

    omega = 1.0
    i_unit = 1j
    kx = omega * tg
    kz = omega * th
    if abs(cs_complex) > 0.0:
        kz_s2 = kx * kx - (omega / cs_complex) ** 2
        kz_p2 = kx * kx - (omega / c2_complex) ** 2
        kz_s = np.sqrt(kz_s2)
        kz_p = np.sqrt(kz_p2)
        mu = rho2 * cs_complex * cs_complex
        f = omega * omega * kz_p * (kx * kx - kz_s2)
        g = ((kz_s2 + kx * kx) ** 2 - 4.0 * kz_s * kz_p * kx * kx) * mu
    else:
        kz_p = np.sqrt(kx * kx - (omega / c2_complex) ** 2)
        if np.real(kz_p) == 0.0 and np.imag(kz_p) < 0.0:
            kz_p = -kz_p
        f = kz_p
        g = rho2

    den = rho1 * f + i_unit * kz * g
    if abs(den) < 1.0e-30:
        return 1.0 + 0.0j
    return -((rho1 * f - i_unit * kz * g) / den)

@njit(fastmath=True)
def get_bathymetry_3d_z(x: float, y: float, bty_x: np.ndarray, bty_y: np.ndarray, bty_z: np.ndarray):
    """
    AT-compatible planar interpolation for 3D bathymetry grid.

    Bellhop3D does not use a smooth bilinear surface for reflection. It splits
    each rectangular bathymetry cell into two triangular facets and uses the
    active facet normal. Returning the facet slopes here makes specular
    reflection match bdry3DMod.f90's n1/n2 selection.
    Returns: (z_interpolated, dz_dx, dz_dy)
    """
    if len(bty_x) == 0 or len(bty_y) == 0:
        return 1e9, 0.0, 0.0  # Safe fallback

    nx = len(bty_x)
    ny = len(bty_y)
    
    # Clip to grid boundaries to prevent out-of-bounds evaluation
    x_c = min(max(x, bty_x[0]), bty_x[-1])
    y_c = min(max(y, bty_y[0]), bty_y[-1])
    
    idx_x = np.searchsorted(bty_x, x_c) - 1
    idx_y = np.searchsorted(bty_y, y_c) - 1
    
    idx_x = max(0, min(idx_x, nx - 2))
    idx_y = max(0, min(idx_y, ny - 2))
    
    x1, x2 = bty_x[idx_x], bty_x[idx_x+1]
    y1, y2 = bty_y[idx_y], bty_y[idx_y+1]
    
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 or dy == 0:
        return bty_z[idx_x, idx_y], 0.0, 0.0
        
    # AT gridded Bellhop3D .bty files store one row per y value, with x
    # varying across columns. Keep the native schema aligned with that
    # (len(y), len(x)) layout used by write_at_bathymetry_3d.
    z00 = bty_z[idx_y, idx_x]
    z10 = bty_z[idx_y, idx_x+1]
    z01 = bty_z[idx_y+1, idx_x]
    z11 = bty_z[idx_y+1, idx_x+1]
    
    # AT chooses between triangles p1-p2-p3 and p1-p3-p4 using the
    # diagonal p1->p3. This is equivalent to dot((x,y)-p1, [-dy, dx]) < 0.
    tri_side = (x_c - x1) * (-dy) + (y_c - y1) * dx
    if tri_side < 0.0:
        # Triangle 1: p1=(x1,y1,z00), p2=(x2,y1,z10), p3=(x2,y2,z11)
        dz_dx = (z10 - z00) / dx
        dz_dy = (z11 - z10) / dy
    else:
        # Triangle 2: p1=(x1,y1,z00), p3=(x2,y2,z11), p4=(x1,y2,z01)
        dz_dx = (z11 - z01) / dx
        dz_dy = (z01 - z00) / dy

    z_interp = z00 + dz_dx * (x_c - x1) + dz_dy * (y_c - y1)
    
    return z_interp, dz_dx, dz_dy


@njit(fastmath=True)
def _grid_node_normal_unscaled(
    ix: int, iy: int, grid_x: np.ndarray, grid_y: np.ndarray, grid_z: np.ndarray
):
    """Return the AT-style unscaled node normal ``(-z_x, -z_y, 1)``."""
    nx = len(grid_x)
    ny = len(grid_y)

    if ix == 0:
        dz_dx = (grid_z[iy, 1] - grid_z[iy, 0]) / (grid_x[1] - grid_x[0])
    elif ix == nx - 1:
        dz_dx = (grid_z[iy, nx - 1] - grid_z[iy, nx - 2]) / (grid_x[nx - 1] - grid_x[nx - 2])
    else:
        dz_dx = (grid_z[iy, ix + 1] - grid_z[iy, ix - 1]) / (grid_x[ix + 1] - grid_x[ix - 1])

    if iy == 0:
        dz_dy = (grid_z[1, ix] - grid_z[0, ix]) / (grid_y[1] - grid_y[0])
    elif iy == ny - 1:
        dz_dy = (grid_z[ny - 1, ix] - grid_z[ny - 2, ix]) / (grid_y[ny - 1] - grid_y[ny - 2])
    else:
        dz_dy = (grid_z[iy + 1, ix] - grid_z[iy - 1, ix]) / (grid_y[iy + 1] - grid_y[iy - 1])

    return -dz_dx, -dz_dy, 1.0


@njit(fastmath=True)
def get_bathymetry_3d_curvature(
    x: float,
    y: float,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    curvilinear: bool,
):
    """Return the local second-derivative matrix used by AT ``C`` grids.

    AT uses planar triangles to locate a curvilinear-grid crossing. At the
    reflection it selects the active lower-left cell and supplements the
    dynamic-ray correction with derivatives of the grid-node normals. This
    routine implements that distinct curvature path.
    """
    if not curvilinear or len(grid_x) < 2 or len(grid_y) < 2:
        return 0.0, 0.0, 0.0

    x_c = min(max(x, grid_x[0]), grid_x[-1])
    y_c = min(max(y, grid_y[0]), grid_y[-1])
    ix = np.searchsorted(grid_x, x_c) - 1
    iy = np.searchsorted(grid_y, y_c) - 1
    ix = max(0, min(ix, len(grid_x) - 2))
    iy = max(0, min(iy, len(grid_y) - 2))

    nx0, ny0, _ = _grid_node_normal_unscaled(ix, iy, grid_x, grid_y, grid_z)
    nx_right, _, _ = _grid_node_normal_unscaled(ix + 1, iy, grid_x, grid_y, grid_z)
    nx_top, ny_top, _ = _grid_node_normal_unscaled(ix, iy + 1, grid_x, grid_y, grid_z)

    z_xx = -(nx_right - nx0) / (grid_x[ix + 1] - grid_x[ix])
    z_xy = -(nx_top - nx0) / (grid_y[iy + 1] - grid_y[iy])
    z_yy = -(ny_top - ny0) / (grid_y[iy + 1] - grid_y[iy])
    normal_length = np.sqrt(nx0 * nx0 + ny0 * ny0 + 1.0)
    return z_xx / normal_length, z_xy / normal_length, z_yy / normal_length


@njit(fastmath=True)
def get_bathymetry_3d_reflection_normal(
    x: float,
    y: float,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    dz_dx: float,
    dz_dy: float,
    curvilinear: bool,
):
    """Return the AT reflection normal for a regular or curvilinear grid."""
    if not curvilinear or len(grid_x) < 2 or len(grid_y) < 2:
        length = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
        return -dz_dx / length, -dz_dy / length, 1.0 / length

    x_c = min(max(x, grid_x[0]), grid_x[-1])
    y_c = min(max(y, grid_y[0]), grid_y[-1])
    ix = np.searchsorted(grid_x, x_c) - 1
    iy = np.searchsorted(grid_y, y_c) - 1
    ix = max(0, min(ix, len(grid_x) - 2))
    iy = max(0, min(iy, len(grid_y) - 2))
    s1 = (x_c - grid_x[ix]) / (grid_x[ix + 1] - grid_x[ix])
    s2 = (y_c - grid_y[iy]) / (grid_y[iy + 1] - grid_y[iy])

    n00x, n00y, n00z = _grid_node_normal_unscaled(ix, iy, grid_x, grid_y, grid_z)
    n10x, n10y, n10z = _grid_node_normal_unscaled(ix + 1, iy, grid_x, grid_y, grid_z)
    n11x, n11y, n11z = _grid_node_normal_unscaled(ix + 1, iy + 1, grid_x, grid_y, grid_z)
    n01x, n01y, n01z = _grid_node_normal_unscaled(ix, iy + 1, grid_x, grid_y, grid_z)

    l00 = np.sqrt(n00x * n00x + n00y * n00y + n00z * n00z)
    l10 = np.sqrt(n10x * n10x + n10y * n10y + n10z * n10z)
    l11 = np.sqrt(n11x * n11x + n11y * n11y + n11z * n11z)
    l01 = np.sqrt(n01x * n01x + n01y * n01y + n01z * n01z)
    n00x, n00y, n00z = n00x / l00, n00y / l00, n00z / l00
    n10x, n10y, n10z = n10x / l10, n10y / l10, n10z / l10
    n11x, n11y, n11z = n11x / l11, n11y / l11, n11z / l11
    n01x, n01y, n01z = n01x / l01, n01y / l01, n01z / l01

    return (
        n00x * (1.0 - s1) * (1.0 - s2) + n10x * s1 * (1.0 - s2) + n11x * s1 * s2 + n01x * (1.0 - s1) * s2,
        n00y * (1.0 - s1) * (1.0 - s2) + n10y * s1 * (1.0 - s2) + n11y * s1 * s2 + n01y * (1.0 - s1) * s2,
        n00z * (1.0 - s1) * (1.0 - s2) + n10z * s1 * (1.0 - s2) + n11z * s1 * s2 + n01z * (1.0 - s1) * s2,
    )

@njit(fastmath=True)
def boundary_crossing_fraction_3d(
    x_old: float, y_old: float, z_old: float,
    x_trial: float, y_trial: float, z_trial: float,
    hit: int,
    z_surface: float,
    ati_x: np.ndarray, ati_y: np.ndarray, ati_z: np.ndarray,
    bty_x: np.ndarray, bty_y: np.ndarray, bty_z: np.ndarray,
    z_bottom_flat: float
):
    """Return the fraction of a trial segment that lands on the active boundary."""
    if hit == 1:
        lo = 0.0
        hi = 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            xm = x_old + mid * (x_trial - x_old)
            ym = y_old + mid * (y_trial - y_old)
            zm = z_old + mid * (z_trial - z_old)
            if len(ati_x) > 0:
                zs, _, _ = get_bathymetry_3d_z(xm, ym, ati_x, ati_y, ati_z)
            else:
                zs = z_surface
            if zm <= zs:
                hi = mid
            else:
                lo = mid
        return hi

    lo = 0.0
    hi = 1.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        xm = x_old + mid * (x_trial - x_old)
        ym = y_old + mid * (y_trial - y_old)
        zm = z_old + mid * (z_trial - z_old)
        if len(bty_x) > 0:
            zb, _, _ = get_bathymetry_3d_z(xm, ym, bty_x, bty_y, bty_z)
        else:
            zb = z_bottom_flat
        if zm >= zb:
            hi = mid
        else:
            lo = mid
    return hi

@njit(fastmath=True)
def _grid_segment_crossing_h(
    pos: float, trial: float, vel: float, grid: np.ndarray
):
    if len(grid) < 2 or abs(vel) < 1.0e-12:
        return 1.0e30

    p = min(max(pos, grid[0]), grid[-1])
    idx = np.searchsorted(grid, p) - 1
    idx = max(0, min(idx, len(grid) - 2))

    low = grid[idx]
    high = grid[idx + 1]
    if trial < low:
        h_cross = (low - pos) / vel
    elif trial > high:
        h_cross = (high - pos) / vel
    else:
        return 1.0e30

    if h_cross >= 0.0:
        return h_cross
    return 1.0e30

@njit(fastmath=True)
def _depth_segment_crossing_h(
    z: float, z_trial: float, vel_z: float, z_grid: np.ndarray
):
    # Match apply_ssp_interface_curvature_correction_3d's grazing guard: do not
    # chatter-clamp steps onto an interior SSP vertex for nearly horizontal rays.
    if len(z_grid) < 2 or abs(vel_z) < 1.0e-3:
        return 1.0e30

    zc = min(max(z, z_grid[0]), z_grid[-1])
    idx = np.searchsorted(z_grid, zc) - 1
    idx = max(0, min(idx, len(z_grid) - 2))

    # Match AT: do not reduce at the top and bottom extrapolation layers.
    if z_trial < z_grid[idx] and idx > 0:
        h_cross = (z_grid[idx] - z) / vel_z
    elif z_trial > z_grid[idx + 1] and idx + 1 < len(z_grid) - 1:
        h_cross = (z_grid[idx + 1] - z) / vel_z
    else:
        return 1.0e30

    if h_cross >= 0.0:
        return h_cross
    return 1.0e30

@njit(fastmath=True)
def _bty_diagonal_crossing_h(
    x: float, y: float, ux: float, uy: float, h: float,
    bty_x: np.ndarray, bty_y: np.ndarray
):
    if len(bty_x) < 2 or len(bty_y) < 2:
        return 1.0e30

    x_c = min(max(x, bty_x[0]), bty_x[-1])
    y_c = min(max(y, bty_y[0]), bty_y[-1])

    idx_x = np.searchsorted(bty_x, x_c) - 1
    idx_y = np.searchsorted(bty_y, y_c) - 1
    idx_x = max(0, min(idx_x, len(bty_x) - 2))
    idx_y = max(0, min(idx_y, len(bty_y) - 2))

    x1, x2 = bty_x[idx_x], bty_x[idx_x + 1]
    y1, y2 = bty_y[idx_y], bty_y[idx_y + 1]
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0.0 or dy == 0.0:
        return 1.0e30

    side0 = (x - x1) * (-dy) + (y - y1) * dx
    side_vel = ux * (-dy) + uy * dx
    if abs(side_vel) < 1.0e-12:
        return 1.0e30

    h_cross = -side0 / side_vel
    if h_cross > 1.0e-9 and h_cross < h:
        return h_cross
    return 1.0e30

@njit(fastmath=True)
def reduce_step_fraction_3d(
    x: float, y: float, z: float,
    ux: float, uy: float, uz: float,
    h: float,
    bty_x: np.ndarray, bty_y: np.ndarray,
    ati_x: np.ndarray, ati_y: np.ndarray,
    ssp_x: np.ndarray, ssp_y: np.ndarray, ssp_z: np.ndarray,
    use_ssp3d: bool
):
    """
    AT ReduceStep3D-compatible grid event reduction.

    This handles non-reflection events that change interpolation segments:
    x/y bathymetry cells, active triangular facet diagonal, SSP z interfaces,
    and H/3D-SSP x/y cells. Top/bottom reflection and ray boxes are handled
    separately by the tracer.
    """
    x_trial = x + h * ux
    y_trial = y + h * uy
    z_trial = z + h * uz

    h_min = h

    hx = _grid_segment_crossing_h(x, x_trial, ux, bty_x)
    if hx < h_min:
        h_min = hx
    hy = _grid_segment_crossing_h(y, y_trial, uy, bty_y)
    if hy < h_min:
        h_min = hy
    hd = _bty_diagonal_crossing_h(x, y, ux, uy, h, bty_x, bty_y)
    if hd < h_min:
        h_min = hd

    hatix = _grid_segment_crossing_h(x, x_trial, ux, ati_x)
    if hatix < h_min:
        h_min = hatix
    hatiy = _grid_segment_crossing_h(y, y_trial, uy, ati_y)
    if hatiy < h_min:
        h_min = hatiy
    hati_diag = _bty_diagonal_crossing_h(x, y, ux, uy, h, ati_x, ati_y)
    if hati_diag < h_min:
        h_min = hati_diag

    hz = _depth_segment_crossing_h(z, z_trial, uz, ssp_z)
    if hz < h_min:
        h_min = hz

    if use_ssp3d:
        hsx = _grid_segment_crossing_h(x, x_trial, ux, ssp_x)
        if hsx < h_min:
            h_min = hsx
        hsy = _grid_segment_crossing_h(y, y_trial, uy, ssp_y)
        if hsy < h_min:
            h_min = hsy

    if h_min < h:
        return max(0.0, h_min / h)
    return 1.0

@njit(fastmath=True)
def reduce_step_3d(x, y, z, ux, uy, uz, h, nominal_h,
                   z_surface, ati_x, ati_y, ati_z, bty_x, bty_y, bty_z, z_bottom,
                   ssp_x, ssp_y, ssp_z, use_ssp3d,
                   source_x, source_y, box_x, box_y, box_z):
    """Limit either RK stage from the original point and its active facets.

    The second call changes only the direction and the current limit; it must
    not rebuild the predictor or select boundary facets at the midpoint.
    """
    reduced = h * reduce_step_fraction_3d(
        x, y, z, ux, uy, uz, h, bty_x, bty_y, ati_x, ati_y,
        ssp_x, ssp_y, ssp_z, use_ssp3d,
    )
    if len(ati_x) > 0:
        top, tx, ty = get_bathymetry_3d_z(x, y, ati_x, ati_y, ati_z)
    else:
        top, tx, ty = z_surface, 0.0, 0.0
    if len(bty_x) > 0:
        bottom, bx, by = get_bathymetry_3d_z(x, y, bty_x, bty_y, bty_z)
    else:
        bottom, bx, by = z_bottom, 0.0, 0.0
    top_velocity = uz - tx * ux - ty * uy
    bottom_velocity = uz - bx * ux - by * uy
    if z - top + h * top_velocity < -np.finfo(np.float64).eps:
        if top_velocity < 0.0:
            reduced = min(reduced, -(z - top) / top_velocity)
    if z - bottom + h * bottom_velocity > np.finfo(np.float64).eps:
        if bottom_velocity > 0.0:
            reduced = min(reduced, -(z - bottom) / bottom_velocity)
    for pos, vel, limit in ((x - source_x, ux, box_x), (y - source_y, uy, box_y), (z, uz, box_z)):
        if abs(pos + h * vel) > limit and abs(vel) > 1e-12:
            reduced = min(reduced, (limit - abs(pos)) / abs(vel))
    return max(reduced, 1e-3 * nominal_h)


@njit(fastmath=False)
def check_boundary_3d(x_old: float, y_old: float, z_old: float, x_new: float, y_new: float, z_new: float, z_surface: float, ati_x: np.ndarray, ati_y: np.ndarray, ati_z: np.ndarray, bty_x: np.ndarray, bty_y: np.ndarray, bty_z: np.ndarray, z_bottom_flat: float):
    """
    Checks if a 3D ray segment intersected the surface or 3D bathymetry.
    Returns: hit_type (-1 for bottom, 1 for surface, 0 for None), local_bottom_depth, dz_dx, dz_dy
    """
    hit = 0
    dz_dx = 0.0
    dz_dy = 0.0
    
    if len(bty_x) > 0:
        z_b_new, dz_dx, dz_dy = get_bathymetry_3d_z(x_new, y_new, bty_x, bty_y, bty_z)
        z_b_old, _, _ = get_bathymetry_3d_z(x_old, y_old, bty_x, bty_y, bty_z)
    else:
        z_b_new = z_bottom_flat
        z_b_old = z_bottom_flat

    if len(ati_x) > 0:
        z_t_new, top_dx, top_dy = get_bathymetry_3d_z(x_new, y_new, ati_x, ati_y, ati_z)
        z_t_old, _, _ = get_bathymetry_3d_z(x_old, y_old, ati_x, ati_y, ati_z)
    else:
        z_t_new = z_surface
        z_t_old = z_surface
        top_dx = 0.0
        top_dy = 0.0
        
    # A solved boundary contact can round a few ulps to the interior. Do not
    # take an entire minimum step outside before recognizing that contact.
    bottom_gap=z_new-z_b_new;old_bottom_gap=z_old-z_b_old
    top_gap=z_new-z_t_new;old_top_gap=z_old-z_t_old
    bottom_precision=8.*np.spacing(max(abs(z_new),abs(z_b_new),1.))
    top_precision=8.*np.spacing(max(abs(z_new),abs(z_t_new),1.))
    if bottom_gap>=-bottom_precision and old_bottom_gap<=bottom_precision and bottom_gap>old_bottom_gap:
        hit = -1
    elif top_gap<=top_precision and old_top_gap>=-top_precision and top_gap<old_top_gap:
        hit = 1
        dz_dx = top_dx
        dz_dy = top_dy
        
    return hit, z_b_new, dz_dx, dz_dy

@njit(fastmath=True)
def reflect_ray_3d(
    xi: float, eta: float, zeta: float,
    hit: int, dz_dx: float, dz_dy: float,
    bot_rho: float, bot_c: float, bot_c_s: float, bot_alpha: float, bot_alpha_s: float,
    c_bnd: float,
    surface_refl_angles: np.ndarray, surface_refl_amp: np.ndarray, surface_refl_phase: np.ndarray,
    bottom_refl_angles: np.ndarray, bottom_refl_amp: np.ndarray, bottom_refl_phase: np.ndarray,
    surf_rho: float = 1.0, surf_c: float = 0.0, surf_c_s: float = 0.0,
    surf_alpha: float = 0.0, surf_alpha_s: float = 0.0,
    bot_grain_speed_ratio: float = 0.0, bot_grain_loss_parameter: float = 0.0,
    normal_x: float = 0.0, normal_y: float = 0.0, normal_z: float = 0.0,
    water_density: float = 1.0,
):
    """
    Performs 3D specular reflection based on incident slowness vector and local terrain normal.
    Returns: (xi_out, eta_out, zeta_out, Reflection_Coefficient)
    """
    if normal_z != 0.0:
        n_x, n_y, n_z = normal_x, normal_y, normal_z
    else:
        norm = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
        n_x = -dz_dx / norm
        n_y = -dz_dy / norm
        n_z = 1.0 / norm
        
    # Reflection: v_out = v_in - 2*(v_in dot n)*n
    v_dot_n = xi * n_x + eta * n_y + zeta * n_z
    
    xi_out = xi - 2 * v_dot_n * n_x
    eta_out = eta - 2 * v_dot_n * n_y
    zeta_out = zeta - 2 * v_dot_n * n_z
    
    # Calculate True Grazing Angle relative to the local inclined 3D plane
    # sin(grazing) = |v_dot_n| / |v|
    v_mag = np.sqrt(xi**2 + eta**2 + zeta**2)
    sin_grazing = abs(v_dot_n) / v_mag
    sin_grazing = min(1.0, max(0.0, sin_grazing)) # Safety clamp
    theta_grazing = np.arcsin(sin_grazing)
    grazing_deg = abs(np.degrees(theta_grazing))

    # The acoustic impedance uses the incident normal wavenumber magnitude.
    # Our geometric normals point toward increasing depth on both surfaces;
    # feeding their signed top dot product would return the reciprocal R.
    if hit == 1:
        if len(surface_refl_angles) > 0:
            amp = np.interp(grazing_deg, surface_refl_angles, surface_refl_amp)
            phase = np.interp(grazing_deg, surface_refl_angles, surface_refl_phase)
            R = amp * np.exp(1j * np.radians(phase))
        elif surf_c < 0.0:
            R = 1.0 + 0.0j
        elif surf_c <= 0.0:
            R = -1.0 + 0.0j
        else:
            tg = np.sqrt(max(0.0, v_mag * v_mag - v_dot_n * v_dot_n))
            R = get_reflection_coef_at(
                abs(v_dot_n), tg,
                water_density, c_bnd,
                surf_rho, surf_c, surf_c_s, surf_alpha, surf_alpha_s,
            )

    # Acquire impedance-based bottom loss
    if hit == -1:
        if len(bottom_refl_angles) > 0:
            amp = np.interp(grazing_deg, bottom_refl_angles, bottom_refl_amp)
            phase = np.interp(grazing_deg, bottom_refl_angles, bottom_refl_phase)
            R = amp * np.exp(1j * np.radians(phase))
        else:
            tg = np.sqrt(max(0.0, v_mag * v_mag - v_dot_n * v_dot_n))
            if bot_grain_speed_ratio > 0.0:
                local_loss = bot_grain_loss_parameter * c_bnd / 1500.0
                grain_cp = bot_grain_speed_ratio * c_bnd * (1.0 + 1j * local_loss)
                R = get_reflection_coef_at_complex(abs(v_dot_n), tg, water_density, c_bnd, bot_rho, grain_cp, 0.0 + 0.0j)
            else:
                R = get_reflection_coef_at(
                    abs(v_dot_n), tg,
                    water_density, c_bnd,
                    bot_rho, bot_c, bot_c_s, bot_alpha, bot_alpha_s,
                )

    return xi_out, eta_out, zeta_out, R

@njit(fastmath=True)
def apply_reflection_curvature_correction(
    p11: complex, p12: complex, p21: complex, p22: complex,
    q11: complex, q12: complex, q21: complex, q22: complex,
    xi_in: float, eta_in: float, zeta_in: float,
    xi_out: float, eta_out: float, zeta_out: float,
    hit: int, dz_dx: float, dz_dy: float,
    z_xx: float, z_xy: float, z_yy: float, c_bnd: float,
    dc_dx: float, dc_dy: float, dc_dz: float,
    normal_x: float = 0.0, normal_y: float = 0.0, normal_z: float = 0.0,
    phi: float = 0.0,
):
    """
    AT-compatible reflection correction for the dynamic ray matrix.

    ``z_xx``, ``z_xy`` and ``z_yy`` are zero for regular grids. Curvilinear
    grids supply AT's local node-normal derivatives. Their reflection normal
    is supplied separately from the same node-normal interpolation.
    """
    if normal_z != 0.0:
        n_x, n_y, n_z = normal_x, normal_y, normal_z
    else:
        norm = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
        n_x = -dz_dx / norm
        n_y = -dz_dy / norm
        n_z = 1.0 / norm

    tx = c_bnd * xi_in
    ty = c_bnd * eta_in
    tz = c_bnd * zeta_in
    tx_out = c_bnd * xi_out
    ty_out = c_bnd * eta_out
    tz_out = c_bnd * zeta_out
    # Incident reflection-plane normal rayn2 = -cross(rayt, nBdry).
    rn2x = -(ty * n_z - tz * n_y)
    rn2y = -(tz * n_x - tx * n_z)
    rn2z = -(tx * n_y - ty * n_x)
    rn2_norm = np.sqrt(rn2x * rn2x + rn2y * rn2y + rn2z * rn2z)
    if rn2_norm < 1e-12:
        return p11, p12, p21, p22
    rn2x /= rn2_norm
    rn2y /= rn2_norm
    rn2z /= rn2_norm
    rn1x = -(ty * rn2z - tz * rn2y)
    rn1y = -(tz * rn2x - tx * rn2z)
    rn1z = -(tx * rn2y - ty * rn2x)

    rn2ox = -(ty_out * n_z - tz_out * n_y)
    rn2oy = -(tz_out * n_x - tx_out * n_z)
    rn2oz = -(tx_out * n_y - ty_out * n_x)
    rn2o_norm = np.sqrt(rn2ox * rn2ox + rn2oy * rn2oy + rn2oz * rn2oz)
    if rn2o_norm < 1e-12:
        return p11, p12, p21, p22
    rn2ox /= rn2o_norm
    rn2oy /= rn2o_norm
    rn2oz /= rn2o_norm
    rn1ox = -(ty_out * rn2oz - tz_out * rn2oy)
    rn1oy = -(tz_out * rn2ox - tx_out * rn2oz)
    rn1oz = -(tx_out * rn2oy - ty_out * rn2ox)

    # Transported ray frame at the incident reflection point.
    rl = np.sqrt(tx * tx + ty * ty)
    if rl > 1e-12:
        e1x = tx * tz / rl
        e1y = ty * tz / rl
        e1z = -rl
        e2x = -ty / rl
        e2y = tx / rl
        e2z = 0.0
    else:
        e1x, e1y, e1z = 1.0, 0.0, 0.0
        e2x, e2y, e2z = 0.0, 1.0, 0.0

    e1x, e2x = np.cos(phi) * e1x - np.sin(phi) * e2x, np.sin(phi) * e1x + np.cos(phi) * e2x
    e1y, e2y = np.cos(phi) * e1y - np.sin(phi) * e2y, np.sin(phi) * e1y + np.cos(phi) * e2y
    e1z, e2z = np.cos(phi) * e1z - np.sin(phi) * e2z, np.sin(phi) * e1z + np.cos(phi) * e2z
    r11 = rn1x * e1x + rn1y * e1y + rn1z * e1z
    r12 = rn1x * e2x + rn1y * e2y + rn1z * e2z
    r21 = -r12
    r22 = rn2x * e2x + rn2y * e2y + rn2z * e2z

    cn1jump = dc_dx * (-rn1ox - rn1x) + dc_dy * (-rn1oy - rn1y) + dc_dz * (-rn1oz - rn1z)
    cn2jump = dc_dx * (-rn2ox - rn2x) + dc_dy * (-rn2oy - rn2y) + dc_dz * (-rn2oz - rn2z)
    csjump = -(dc_dx * (tx_out - tx) + dc_dy * (ty_out - ty) + dc_dz * (tz_out - tz))

    th = tx * n_x + ty * n_y + tz * n_z
    tbx = tx - th * n_x
    tby = ty - th * n_y
    tbz = tz - th * n_z
    tg = np.sqrt(tbx * tbx + tby * tby + tbz * tbz)
    horizontal_norm = np.sqrt(tx * tx + ty * ty)
    reflection_plane_norm = np.sqrt(rn2x * rn2x + rn2y * rn2y)
    if abs(th) > 1e-12 and horizontal_norm > 1e-12 and reflection_plane_norm > 1e-12:
        t_rot_x = tx / horizontal_norm
        t_rot_y = ty / horizontal_norm
        n_rot_x = rn2x / reflection_plane_norm
        n_rot_y = rn2y / reflection_plane_norm
        d11 = (
            z_xx * t_rot_x * t_rot_x
            + 2.0 * z_xy * t_rot_x * t_rot_y
            + z_yy * t_rot_y * t_rot_y
        )
        d12 = (
            z_xx * t_rot_x * n_rot_x
            + z_xy * (t_rot_x * n_rot_y + t_rot_y * n_rot_x)
            + z_yy * t_rot_y * n_rot_y
        )
        d22 = (
            z_xx * n_rot_x * n_rot_x
            + 2.0 * z_xy * n_rot_x * n_rot_y
            + z_yy * n_rot_y * n_rot_y
        )
        rm = tg / th
        r1 = 2.0 * d11 / (c_bnd * c_bnd * th) + rm * (2.0 * cn1jump - rm * csjump) / (c_bnd * c_bnd)
        r2 = 2.0 * d12 / c_bnd * np.sign(-th) + rm * cn2jump / (c_bnd * c_bnd)
        r3 = 2.0 * d22 * th
    else:
        r1 = 0.0
        r2 = 0.0
        r3 = 0.0

    # Rotate p/q into the reflection-plane normal basis, apply the AT
    # gradient/curvature correction, and rotate p back.
    ptilde1 = r11 * p11 + r12 * p21
    ptilde2 = r11 * p12 + r12 * p22
    phat1 = r21 * p11 + r22 * p21
    phat2 = r21 * p12 + r22 * p22

    qtilde1 = r11 * q11 + r12 * q21
    qtilde2 = r11 * q12 + r12 * q22
    qhat1 = r21 * q11 + r22 * q21
    qhat2 = r21 * q12 + r22 * q22

    ptilde1 = ptilde1 + qtilde1 * r1 - qhat1 * r2
    ptilde2 = ptilde2 + qtilde2 * r1 - qhat2 * r2
    phat1 = phat1 + qtilde1 * r2 + qhat1 * r3
    phat2 = phat2 + qtilde2 * r2 + qhat2 * r3

    p11_out = r11 * ptilde1 + r21 * phat1
    p12_out = r11 * ptilde2 + r21 * phat2
    p21_out = r12 * ptilde1 + r22 * phat1
    p22_out = r12 * ptilde2 + r22 * phat2

    return p11_out, p12_out, p21_out, p22_out

@njit(fastmath=True)
def apply_ssp_interface_curvature_correction_3d(
    p11: complex, p12: complex, p21: complex, p22: complex,
    q11: complex, q12: complex, q21: complex, q22: complex,
    xi: float, eta: float, zeta: float, c_bnd: float,
    n_x: float, n_y: float, n_z: float,
    dc_dx_jump: float, dc_dy_jump: float, dc_dz_jump: float,
    phi: float = 0.0,
):
    """
    AT Step3DMod CurvatureCorrection for sound-speed gradient jumps.

    This correction is applied when ReduceStep3D lands a ray exactly on an SSP
    segment interface. It updates P while Q remains continuous.
    """
    th = xi * n_x + eta * n_y + zeta * n_z
    sin_grazing = abs(c_bnd * th)
    # The paraxial gradient-jump correction scales as cot(alpha_g) = tg / th and
    # becomes singular for channel-axis grazing rays trapped along a piecewise-linear
    # SSP vertex (|sin(alpha_g)| < 1e-3, i.e., grazing angle < 0.057 deg).
    if abs(th) < 1.0e-12 or sin_grazing < 1.0e-3:
        return p11, p12, p21, p22

    tbx = xi - th * n_x
    tby = eta - th * n_y
    tbz = zeta - th * n_z
    tb_norm = np.sqrt(tbx * tbx + tby * tby + tbz * tbz)
    if tb_norm < 1.0e-12:
        return p11, p12, p21, p22
    tbx /= tb_norm
    tby /= tb_norm
    tbz /= tb_norm
    tg = xi * tbx + eta * tby + zeta * tbz

    ux = c_bnd * xi
    uy = c_bnd * eta
    uz = c_bnd * zeta

    rn2x = uy * n_z - uz * n_y
    rn2y = uz * n_x - ux * n_z
    rn2z = ux * n_y - uy * n_x
    rn2_norm = np.sqrt(rn2x * rn2x + rn2y * rn2y + rn2z * rn2z)
    if rn2_norm < 1.0e-12:
        return p11, p12, p21, p22
    rn2x /= rn2_norm
    rn2y /= rn2_norm
    rn2z /= rn2_norm

    rn1x = -(uy * rn2z - uz * rn2y)
    rn1y = -(uz * rn2x - ux * rn2z)
    rn1z = -(ux * rn2y - uy * rn2x)

    cn1jump = dc_dx_jump * rn1x + dc_dy_jump * rn1y + dc_dz_jump * rn1z
    cn2jump = dc_dx_jump * rn2x + dc_dy_jump * rn2y + dc_dz_jump * rn2z
    csjump = dc_dx_jump * ux + dc_dy_jump * uy + dc_dz_jump * uz

    rm = tg / th
    r1 = rm * (2.0 * cn1jump - rm * csjump) / (c_bnd * c_bnd)
    r2 = rm * cn2jump / (c_bnd * c_bnd)

    rl = np.sqrt(ux * ux + uy * uy)
    if rl > 1.0e-12:
        e1x = ux * uz / rl
        e1y = uy * uz / rl
        e1z = -rl
        e2x = -uy / rl
        e2y = ux / rl
        e2z = 0.0
    else:
        e1x, e1y, e1z = 1.0, 0.0, 0.0
        e2x, e2y, e2z = 0.0, 1.0, 0.0

    e1x, e2x = np.cos(phi) * e1x - np.sin(phi) * e2x, np.sin(phi) * e1x + np.cos(phi) * e2x
    e1y, e2y = np.cos(phi) * e1y - np.sin(phi) * e2y, np.sin(phi) * e1y + np.cos(phi) * e2y
    e1z, e2z = np.cos(phi) * e1z - np.sin(phi) * e2z, np.sin(phi) * e1z + np.cos(phi) * e2z
    rot11 = rn1x * e1x + rn1y * e1y + rn1z * e1z
    rot12 = rn1x * e2x + rn1y * e2y + rn1z * e2z
    rot21 = -rot12
    rot22 = rn2x * e2x + rn2y * e2y + rn2z * e2z

    ptilde1 = rot11 * p11 + rot12 * p21
    ptilde2 = rot11 * p12 + rot12 * p22
    phat1 = rot21 * p11 + rot22 * p21
    phat2 = rot21 * p12 + rot22 * p22

    qtilde1 = rot11 * q11 + rot12 * q21
    qtilde2 = rot11 * q12 + rot12 * q22
    qhat1 = rot21 * q11 + rot22 * q21
    qhat2 = rot21 * q12 + rot22 * q22

    ptilde1 = ptilde1 - qtilde1 * r1 - qhat1 * r2
    ptilde2 = ptilde2 - qtilde2 * r1 - qhat2 * r2
    phat1 = phat1 - qtilde1 * r2
    phat2 = phat2 - qtilde2 * r2

    p11_out = rot11 * ptilde1 + rot21 * phat1
    p12_out = rot11 * ptilde2 + rot21 * phat2
    p21_out = rot12 * ptilde1 + rot22 * phat1
    p22_out = rot12 * ptilde2 + rot22 * phat2

    return p11_out, p12_out, p21_out, p22_out

@njit(fastmath=True)
def crossed_interior_z_interface(z_old: float, z_new: float, z_grid: np.ndarray):
    if len(z_grid) < 3:
        return False
    if z_new > z_old:
        for i in range(1, len(z_grid) - 1):
            if z_old < z_grid[i] and z_new >= z_grid[i]:
                return True
    elif z_new < z_old:
        for i in range(1, len(z_grid) - 1):
            if z_old > z_grid[i] and z_new <= z_grid[i]:
                return True
    return False
