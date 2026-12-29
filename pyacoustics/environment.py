import numpy as np
from scipy.interpolate import CubicSpline, CubicHermiteSpline
from numba import njit
from pyacoustics.schema import SSPModel


def at_pchip_coefficients(depths, values):
    """AT's monotone cubic: project clamped-spline derivatives into slope bounds.

    AT limits the real and imaginary parts separately and converts the inputs
    to each limiter to default Fortran REAL precision. Coefficients use SciPy's
    descending-power convention, as do the existing spline evaluators.
    """
    x = np.asarray(depths, dtype=np.float64)
    y = np.asarray(values)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
        raise ValueError("AT PCHIP requires finite paired samples with strictly increasing depths")
    if len(x) == 2:
        slope = (y[1] - y[0]) / (x[1] - x[0])
        return CubicHermiteSpline(x, y, np.asarray([slope, slope])).c

    def component_coefficients(v):
        spacing = np.diff(x)
        slopes = np.diff(v) / spacing
        left = ((2*spacing[0]+spacing[1])*slopes[0]-spacing[0]*slopes[1])/(spacing[0]+spacing[1])
        right = ((2*spacing[-1]+spacing[-2])*slopes[-1]-spacing[-1]*slopes[-2])/(spacing[-1]+spacing[-2])
        def endpoint(first, second, derivative):
            first, second, derivative = (float(np.float32(a)) for a in (first, second, derivative))
            if first * derivative <= 0:
                return 0.
            if first * second <= 0 and abs(derivative) > abs(3*first):
                return 3*first
            return derivative
        left = endpoint(slopes[0], slopes[1], left)
        right = endpoint(slopes[-1], slopes[-2], right)
        spline = CubicSpline(x, v, bc_type=((1, left), (1, right)))
        derivatives = spline(x, 1)
        derivatives[0], derivatives[-1] = left, right
        for i in range(1, len(x)-1):
            a, b, derivative = (float(np.float32(t)) for t in (slopes[i-1], slopes[i], derivatives[i]))
            if a*b <= 0:
                derivatives[i] = 0.
            elif a > 0:
                derivatives[i] = np.clip(derivative, 0., 3*min(a, b))
            else:
                derivatives[i] = np.clip(derivative, 3*max(a, b), 0.)
        return CubicHermiteSpline(x, v, derivatives).c

    real = component_coefficients(y.real)
    return real + 1j*component_coefficients(y.imag) if np.iscomplexobj(y) else real

# ==========================================
# Numba JIT Core Functions (Fast Path)
# ==========================================

@njit(fastmath=True)
def evaluate_linear_ssp(z_q: float, z_arr: np.ndarray, c_arr: np.ndarray) -> tuple[float, float, float]:
    """
    Evaluates sound speed and gradient using piecewise linear interpolation.
    Returns: (c, dc_dz, d2c_dz2)
    """
    n = len(z_arr)
    # Handle out of bounds by linear extrapolation from ends
    if z_q <= z_arr[0]:
        dc_dz = (c_arr[1] - c_arr[0]) / (z_arr[1] - z_arr[0])
        c = c_arr[0] + dc_dz * (z_q - z_arr[0])
        return c, dc_dz, 0.0
    if z_q >= z_arr[-1]:
        dc_dz = (c_arr[-1] - c_arr[-2]) / (z_arr[-1] - z_arr[-2])
        c = c_arr[-1] + dc_dz * (z_q - z_arr[-1])
        return c, dc_dz, 0.0
        
    # Binary search for the correct interval
    idx = np.searchsorted(z_arr, z_q) - 1
    
    dz = z_arr[idx+1] - z_arr[idx]
    dc = c_arr[idx+1] - c_arr[idx]
    
    dc_dz = dc / dz
    c = c_arr[idx] + dc_dz * (z_q - z_arr[idx])
    
    return c, dc_dz, 0.0

@njit(fastmath=True)
def evaluate_spline_ssp(z_q: float, z_arr: np.ndarray, c_coeffs: np.ndarray) -> tuple[float, float, float]:
    """
    Evaluates sound speed and gradient using AT terminal-cubic extrapolation.
    c_coeffs is expected to be shape (4, N-1) from scipy CubicSpline.
    Returns: (c, dc_dz, d2c_dz2)
    """
    # AT retains the terminal cubic for SSP extrapolation and endpoint Hessians.
    idx = max(0, min(np.searchsorted(z_arr, z_q) - 1, len(z_arr) - 2))
    dx = z_q - z_arr[idx]
    
    # Cubic polynomial evaluation
    c = c_coeffs[3, idx] + c_coeffs[2, idx] * dx + c_coeffs[1, idx] * dx**2 + c_coeffs[0, idx] * dx**3
    dc_dz = c_coeffs[2, idx] + 2 * c_coeffs[1, idx] * dx + 3 * c_coeffs[0, idx] * dx**2
    d2c_dz2 = 2 * c_coeffs[1, idx] + 6 * c_coeffs[0, idx] * dx
    
    return c, dc_dz, d2c_dz2

@njit(fastmath=True)
def evaluate_n2linear_ssp(z_q: float, z_arr: np.ndarray, c_arr: np.ndarray) -> tuple[float, float, float]:
    """
    Evaluates sound speed and gradient using n^2 linear interpolation.
    1/c^2 is linear in z.
    Returns: (c, dc_dz, d2c_dz2)
    """
    n = len(z_arr)
    if z_q <= z_arr[0]:
        n1sq = 1.0 / (c_arr[0] * c_arr[0])
        n2sq = 1.0 / (c_arr[1] * c_arr[1])
        dn2_dz = (n2sq - n1sq) / (z_arr[1] - z_arr[0])
        nsq = n1sq + dn2_dz * (z_q - z_arr[0])
        c = 1.0 / np.sqrt(nsq)
        dc_dz = -0.5 * (c**3) * dn2_dz
        d2c_dz2 = 0.75 * (c**5) * (dn2_dz**2)
        return c, dc_dz, d2c_dz2
        
    if z_q >= z_arr[-1]:
        n1sq = 1.0 / (c_arr[-2] * c_arr[-2])
        n2sq = 1.0 / (c_arr[-1] * c_arr[-1])
        dn2_dz = (n2sq - n1sq) / (z_arr[-1] - z_arr[-2])
        nsq = n2sq + dn2_dz * (z_q - z_arr[-1])
        c = 1.0 / np.sqrt(nsq)
        dc_dz = -0.5 * (c**3) * dn2_dz
        d2c_dz2 = 0.75 * (c**5) * (dn2_dz**2)
        return c, dc_dz, d2c_dz2
        
    idx = np.searchsorted(z_arr, z_q) - 1
    z1, z2 = z_arr[idx], z_arr[idx+1]
    c1, c2 = c_arr[idx], c_arr[idx+1]
    
    n1sq = 1.0 / (c1 * c1)
    n2sq = 1.0 / (c2 * c2)
    
    dn2_dz = (n2sq - n1sq) / (z2 - z1)
    nsq = n1sq + dn2_dz * (z_q - z1)
    
    c = 1.0 / np.sqrt(nsq)
    dc_dz = -0.5 * (c**3) * dn2_dz
    d2c_dz2 = 0.75 * (c**5) * (dn2_dz**2)
    
    return c, dc_dz, d2c_dz2


@njit(fastmath=True)
def evaluate_analytic_munk_ssp(z_q: float) -> tuple[float, float, float]:
    """Evaluate Bellhop's built-in analytic Munk SSP and its z derivatives."""

    c0 = 1500.0
    epsilon = 0.00737
    depth_scale = 1300.0
    x = 2.0 * (z_q - depth_scale) / depth_scale
    dx_dz = 2.0 / depth_scale
    exp_neg_x = np.exp(-x)
    c = c0 * (1.0 + epsilon * (x - 1.0 + exp_neg_x))
    dc_dz = c0 * epsilon * (1.0 - exp_neg_x) * dx_dz
    d2c_dz2 = c0 * epsilon * exp_neg_x * dx_dz * dx_dz
    return c, dc_dz, d2c_dz2

@njit(fastmath=True)
def evaluate_quad2d_ssp(
    r_q: float, z_q: float, r_arr: np.ndarray, z_arr: np.ndarray, c_matrix: np.ndarray,
    range_cell: int = -1, depth_cell: int = -1,
) -> tuple[float, float, float, float]:
    """
    Evaluate a Bellhop Q/range-dependent SSP with bilinear interpolation.
    Returns: (c, dc_dr, dc_dz, d2c_dz2). The Q branch is piecewise linear
    in range and depth, so d2c/dz2 is zero inside a cell.
    """
    nr = len(r_arr)
    nz = len(z_arr)

    ir = np.searchsorted(r_arr, r_q) - 1 if range_cell < 0 else range_cell
    iz = np.searchsorted(z_arr, z_q) - 1 if depth_cell < 0 else depth_cell
    if ir < 0:
        ir = 0
    elif ir > nr - 2:
        ir = nr - 2
    if iz < 0:
        iz = 0
    elif iz > nz - 2:
        iz = nz - 2

    dr = r_arr[ir + 1] - r_arr[ir]
    dz = z_arr[iz + 1] - z_arr[iz]
    if dr == 0.0:
        dr = 1.0
    if dz == 0.0:
        dz = 1.0

    sr = (r_q - r_arr[ir]) / dr
    sz = (z_q - z_arr[iz]) / dz
    if sr < 0.0:
        sr = 0.0
    elif sr > 1.0:
        sr = 1.0
    if sz < 0.0:
        sz = 0.0
    elif sz > 1.0:
        sz = 1.0

    c00 = c_matrix[iz, ir]
    c01 = c_matrix[iz, ir + 1]
    c10 = c_matrix[iz + 1, ir]
    c11 = c_matrix[iz + 1, ir + 1]

    c_top = c00 + sr * (c01 - c00)
    c_bottom = c10 + sr * (c11 - c10)
    c = c_top + sz * (c_bottom - c_top)

    dc_dr_top = (c01 - c00) / dr
    dc_dr_bottom = (c11 - c10) / dr
    dc_dr = dc_dr_top + sz * (dc_dr_bottom - dc_dr_top)
    dc_dz = (c_bottom - c_top) / dz

    return c, dc_dr, dc_dz, 0.0

@njit(fastmath=True)
def evaluate_hexahedral_ssp_3d(
    x_q: float, y_q: float, z_q: float,
    x_arr: np.ndarray, y_arr: np.ndarray, z_arr: np.ndarray, c_grid: np.ndarray
) -> tuple[float, float, float, float, float]:
    """
    Evaluates a Bellhop3D H/hexahedral SSP with AT-compatible interpolation.
    Returns: (c, dc_dx, dc_dy, dc_dz, d2c_dz2). The H branch is piecewise
    linear in each cell, so second derivatives are zero inside a cell.
    """
    nx = len(x_arr)
    ny = len(y_arr)
    nz = len(z_arr)

    ix = np.searchsorted(x_arr, x_q) - 1
    iy = np.searchsorted(y_arr, y_q) - 1
    iz = np.searchsorted(z_arr, z_q) - 1

    if ix < 0:
        ix = 0
    elif ix > nx - 2:
        ix = nx - 2

    if iy < 0:
        iy = 0
    elif iy > ny - 2:
        iy = ny - 2

    if iz < 0:
        iz = 0
    elif iz > nz - 2:
        iz = nz - 2

    dx = x_arr[ix + 1] - x_arr[ix]
    dy = y_arr[iy + 1] - y_arr[iy]
    dz = z_arr[iz + 1] - z_arr[iz]

    s1 = (x_q - x_arr[ix]) / dx
    if s1 < 0.0:
        s1 = 0.0
    elif s1 > 1.0:
        s1 = 1.0

    s2 = (y_q - y_arr[iy]) / dy
    if s2 < 0.0:
        s2 = 0.0
    elif s2 > 1.0:
        s2 = 1.0

    s3_m = z_q - z_arr[iz]

    cz11 = (c_grid[ix, iy, iz + 1] - c_grid[ix, iy, iz]) / dz
    cz12 = (c_grid[ix + 1, iy, iz + 1] - c_grid[ix + 1, iy, iz]) / dz
    cz21 = (c_grid[ix, iy + 1, iz + 1] - c_grid[ix, iy + 1, iz]) / dz
    cz22 = (c_grid[ix + 1, iy + 1, iz + 1] - c_grid[ix + 1, iy + 1, iz]) / dz

    c11 = c_grid[ix, iy, iz] + s3_m * cz11
    c21 = c_grid[ix + 1, iy, iz] + s3_m * cz12
    c12 = c_grid[ix, iy + 1, iz] + s3_m * cz21
    c22 = c_grid[ix + 1, iy + 1, iz] + s3_m * cz22

    c1_y = c11 + s1 * (c21 - c11)
    c2_y = c12 + s1 * (c22 - c12)
    dc_dy = (c2_y - c1_y) / dy

    c1_x = c11 + s2 * (c12 - c11)
    c2_x = c21 + s2 * (c22 - c21)
    c = c1_x + s1 * (c2_x - c1_x)
    dc_dx = (c2_x - c1_x) / dx

    cz1 = cz11 + s2 * (cz21 - cz11)
    cz2 = cz12 + s2 * (cz22 - cz12)
    dc_dz = cz1 + s1 * (cz2 - cz1)

    return c, dc_dx, dc_dy, dc_dz, 0.0

# ==========================================
# Python Object Oriented Wrapper
# ==========================================

class SSPInterpolator:
    """
    Provides sound speed profiling interpolations.
    Extracts pure numpy arrays suitable to be passed into Numba @njit functions.
    """
    def __init__(self, ssp_model: SSPModel):
        self.type = ssp_model.type
        self.z_arr = np.array([layer.depth for layer in ssp_model.data], dtype=np.float64)
        self.c_arr = np.array([layer.c for layer in ssp_model.data], dtype=np.float64)
        self.density_arr = np.array([layer.density for layer in ssp_model.data], dtype=np.float64)
        self.attenuation_arr = np.array([layer.attenuation for layer in ssp_model.data], dtype=np.float64)
        self.r_arr = np.array([] if ssp_model.ranges is None else ssp_model.ranges, dtype=np.float64)
        self.c_matrix = (
            None if ssp_model.c_matrix is None else np.asarray(ssp_model.c_matrix, dtype=np.float64)
        )
        self.x_arr = None if ssp_model.x is None else np.asarray(ssp_model.x, dtype=np.float64)
        self.y_arr = None if ssp_model.y is None else np.asarray(ssp_model.y, dtype=np.float64)
        self.ssp3d_z_arr = None if ssp_model.z is None else np.asarray(ssp_model.z, dtype=np.float64)
        self.c_grid = None if ssp_model.c is None else np.asarray(ssp_model.c, dtype=np.float64)
        
        # Precompute spline coefficients if necessary
        self.c_coeffs = None
        if self.type in {"spline", "pchip"}:
            cs = (
                CubicSpline(self.z_arr, self.c_arr, bc_type="not-a-knot")
                if self.type == "spline"
                else None
            )
            self.c_coeffs = cs.c if cs is not None else at_pchip_coefficients(self.z_arr, self.c_arr)

    def evaluate(self, z: float) -> tuple[float, float, float]:
        """
        Python-level evaluation (useful for testing and plotting).
        For hot-loops, do not call this. Pass `z_arr`, `c_arr`, and `c_coeffs` 
        directly into the numba compiled functions.
        """
        if self.type == "c-linear":
            return evaluate_linear_ssp(z, self.z_arr, self.c_arr)
        elif self.type in {"spline", "pchip"}:
            return evaluate_spline_ssp(z, self.z_arr, self.c_coeffs)
        elif self.type == "n2-linear":
            return evaluate_n2linear_ssp(z, self.z_arr, self.c_arr)
        elif self.type == "analytic":
            return evaluate_analytic_munk_ssp(z)
        elif self.type == "quad-2d":
            c, _, dc_dz, d2c_dz2 = self.evaluate_range_depth(0.0, z)
            return c, dc_dz, d2c_dz2
        else:
            raise NotImplementedError(f"SSP type {self.type} not implemented yet.")

    def evaluate_range_depth(self, r: float, z: float) -> tuple[float, float, float, float]:
        """Evaluate a range-dependent SSP at ``(range_m, depth_m)``."""
        if self.type != "quad-2d":
            c, dc_dz, d2c_dz2 = self.evaluate(z)
            return c, 0.0, dc_dz, d2c_dz2
        if self.c_matrix is None or self.r_arr.size == 0:
            raise ValueError("quad-2d SSP requires ranges and c_matrix")
        if self.c_matrix.shape != (self.z_arr.size, self.r_arr.size):
            raise ValueError("quad-2d c_matrix shape must be (depth_count, range_count)")
        return evaluate_quad2d_ssp(float(r), float(z), self.r_arr, self.z_arr, self.c_matrix)

    def evaluate_3d(self, x: float, y: float, z: float) -> tuple[float, float, float, float, float]:
        """Evaluate a Bellhop3D hexahedral SSP at ``(x_m, y_m, depth_m)``."""
        if self.type != "hexahedral-3d":
            c, dc_dz, d2c_dz2 = self.evaluate(z)
            return c, 0.0, 0.0, dc_dz, d2c_dz2
        if self.x_arr is None or self.y_arr is None or self.ssp3d_z_arr is None or self.c_grid is None:
            raise ValueError("hexahedral-3d SSP requires x, y, z, and c grids")
        expected_shape = (self.x_arr.size, self.y_arr.size, self.ssp3d_z_arr.size)
        if self.c_grid.shape != expected_shape:
            raise ValueError("hexahedral-3d c grid shape must be (x_count, y_count, z_count)")
        return evaluate_hexahedral_ssp_3d(
            float(x),
            float(y),
            float(z),
            self.x_arr,
            self.y_arr,
            self.ssp3d_z_arr,
            self.c_grid,
        )

    def evaluate_density(self, z: float) -> float:
        """Linearly interpolate density on the SSP depth grid."""
        return float(np.interp(z, self.z_arr, self.density_arr))
