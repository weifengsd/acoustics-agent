"""Complex water-speed profile and AT-compatible travel-time loss for 3D rays."""
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline

from pyacoustics.environment import at_pchip_coefficients
from pyacoustics.solvers.attenuation import attenuation_array_to_db_per_wavelength, volume_attenuation_db_per_km


def prepare_water_profile(environment, frequency_hz):
    layers = environment.ssp.data
    z = np.asarray([p.depth for p in layers], dtype=np.float64)
    c = np.asarray([p.c for p in layers], dtype=np.float64)
    loss = np.asarray([p.attenuation for p in layers], dtype=np.float64)
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("Bellhop3D frequency must be finite and positive")
    if environment.ssp.type == "hexahedral-3d" and environment.absorption_model is None and not np.any(loss != 0):
        return np.zeros(0), np.zeros(0, dtype=np.complex128), np.zeros((4, 1), dtype=np.complex128)
    if len(z) < 2 or not np.isfinite(z).all() or np.any(np.diff(z) <= 0):
        raise ValueError("Bellhop3D water SSP depths must be finite and strictly increasing")
    if not np.isfinite(c).all() or np.any(c <= 0) or not np.isfinite(loss).all() or np.any(loss < 0):
        raise ValueError("Bellhop3D water speeds and attenuation must be finite, with c>0 and loss>=0")
    db_wave = attenuation_array_to_db_per_wavelength(loss, c, frequency_hz, environment.attenuation_units)
    volume = volume_attenuation_db_per_km(environment, frequency_hz)
    if not np.isfinite(volume) or volume < 0:
        raise ValueError("Bellhop3D volume attenuation must be finite and nonnegative")
    ci = db_wave*c/(8.6858896*2*np.pi) + volume*c*c/(8685.8896*2*np.pi*frequency_hz)
    if np.any(ci > c):
        raise ValueError("Bellhop3D imaginary water speed exceeds real speed, as prohibited by AT")
    if not np.any(ci != 0):
        return np.zeros(0), np.zeros(0, dtype=np.complex128), np.zeros((4, 1), dtype=np.complex128)
    nodes = c + 1j*ci
    kind = environment.ssp.type
    if kind == "hexahedral-3d":
        hz = np.asarray(environment.ssp.z)
        if len(z) < len(hz) or not np.array_equal(z[:len(hz)], hz):
            raise ValueError("Absorbing H SSP requires ENV placeholder depths to match every H z node")
        z, nodes = hz.copy(), nodes[:len(hz)]
    coefficients = np.zeros((4, max(len(z)-1, 1)), dtype=np.complex128)
    if kind == "spline":
        coefficients = CubicSpline(z, nodes, bc_type="not-a-knot").c
    elif kind == "pchip":
        coefficients = at_pchip_coefficients(z, nodes)
    return z, nodes, coefficients


@njit(fastmath=True)
def water_medium_3d(z, ssp_type, medium, depths, nodes, coefficients):
    """Return ray medium and imaginary speed; H loss uses its ENV vertical column."""
    if len(depths) == 0:
        return medium, 0.
    i = max(0, min(np.searchsorted(depths, z)-1, len(depths)-2))
    dz = depths[i+1]-depths[i]
    w = (z-depths[i])/dz
    if ssp_type == 2:
        n0, n1 = 1/(nodes[i]*nodes[i]), 1/(nodes[i+1]*nodes[i+1])
        value = 1/np.sqrt(n0+w*(n1-n0))
        c = value.real
        cz = -.5*c**3*((n1-n0)/dz).real
        return (c, 0., 0., cz, 3*cz*cz/c), value.imag
    if ssp_type == 1:
        dx = z-depths[i]
        value = coefficients[3, i]+dx*(coefficients[2, i]+dx*(coefficients[1, i]+dx*coefficients[0, i]))
        cz = (coefficients[2, i]+dx*(2*coefficients[1, i]+3*dx*coefficients[0, i])).real
        czz = (2*coefficients[1, i]+6*dx*coefficients[0, i]).real
        return (value.real, 0., 0., cz, czz), value.imag
    ci = ((1-w)*nodes[i]+w*nodes[i+1]).imag
    return medium, ci


@njit(fastmath=False)
def require_finite_dynamic_3d(q11, q12, q21, q22, p11, p12, p21, p22, x, y, z):
    limit = np.sqrt(np.finfo(np.float64).max/2.)
    for value in (q11, q12, q21, q22, p11, p12, p21, p22):
        if not np.isfinite(value.real) or not np.isfinite(value.imag) or abs(value) > limit:
            raise FloatingPointError("Bellhop3D dynamic matrix diverged during integration at x/y/z", x, y, z)
