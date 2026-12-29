"""
Gaussian Beam Summation (Geometric Gaussian Beams) for coherent TL.
Scatter approach matching AT Bellhop's InfluenceGeoGaussianCart (influence.f90 L510-635).

Key AT formulas (for point source, RunType 'R'):
  Ratio1 = sqrt(|cos(alpha)|) / sqrt(2*pi)
  q0 = c_src / Dalpha
  sigma = |q / q0|
  sigma1 = max(sigma, min(0.2*freq*tau, pi*lambda))
  const = Ratio1 * sqrt(c / (q0 * sigma1)) * Amp
  W = sqrt(sigma / sigma1) * exp(-0.5 * (n/sigma1)^2)
  Amp_field = const * W
  
Post-scaling (ScalePressure): U *= -1.0 / sqrt(r)  for Geometric beams
"""

import numpy as np
from numba import njit, prange


@njit(fastmath=False)
def _duplicate_segment_2d(length_m, range_m):
    # AT SPACING is positive and bounded below by the smallest normal value.
    spacing = max(abs(np.spacing(range_m)), np.finfo(np.float64).tiny)
    return length_m < 1000.0 * spacing


@njit(fastmath=False)
def _range_roundoff_tolerance_2d(start_m, end_m, point_count):
    scale = max(1.0, abs(start_m), abs(end_m))
    return np.finfo(np.float64).eps * max(1, point_count) * scale


@njit(fastmath=False)
def _incoming_range_segment_2d(receiver_m, start_m, end_m, tolerance_m):
    # Use the incoming limit at numerically coincident vertices. AT's minimum
    # event advance selects this limit; raw rounding must not change it.
    if end_m >= start_m:
        return receiver_m > start_m + tolerance_m and receiver_m <= end_m + tolerance_m
    return receiver_m < start_m - tolerance_m and receiver_m >= end_m - tolerance_m


@njit(fastmath=False)
def _validate_gaussian_axis_2d(values):
    if values.size == 0:
        raise ValueError("Gaussian receiver axes must be nonempty")
    for index in range(values.size):
        if not np.isfinite(values[index]) or (index and values[index] <= values[index-1]):
            raise ValueError("Gaussian receiver axes must be finite and strictly increasing")


def cerveny_epsilon(
    *,
    width: str,
    frequency: float,
    c_src: float,
    d_alpha: float,
    loop_range_km: float,
    epsilon_multiplier: float,
    launch_angle_rad: float,
    source_dc_dz: float,
) -> complex:
    """Return the AT-style paraxial-beam initial curvature parameter."""
    if frequency <= 0.0 or c_src <= 0.0 or d_alpha <= 0.0:
        raise ValueError("Cerveny beams require positive frequency, sound speed, and ray spacing")
    omega = 2.0 * np.pi * frequency
    kind = width.upper()
    if kind == "F":
        half_width = 2.0 / ((omega / c_src) * d_alpha)
        epsilon = 0.5j * omega * half_width * half_width
    elif kind == "M":
        if loop_range_km <= 0.0:
            raise ValueError("Cerveny minimum-width beams require a positive loop range")
        half_width = np.sqrt(2.0 * c_src * 1000.0 * loop_range_km / omega)
        epsilon = 0.5j * omega * half_width * half_width
    elif kind == "W":
        if abs(source_dc_dz) < 1.0e-15:
            epsilon = 1.0e10 + 0.0j
        else:
            epsilon = (-np.sin(launch_angle_rad) / np.cos(launch_angle_rad) ** 2) * c_src * c_src / source_dc_dz
    else:
        raise ValueError("Cerveny beam width must be one of 'F', 'M', or 'W'")
    return complex(epsilon_multiplier) * epsilon


def _cerveny_branch_sqrt(q_values: np.ndarray, width: str) -> np.ndarray:
    """Track the square-root branch continuously using AT's branch-cut rule."""
    values = np.empty(q_values.size, dtype=np.complex128)
    sign = 1.0
    values[0] = np.sqrt(q_values[0])
    wkb = width.upper() == "W"
    for index in range(1, q_values.size):
        previous = q_values[index - 1]
        current = q_values[index]
        crossed = _cerveny_crosses_branch(previous, current, wkb=wkb)
        if crossed:
            sign = -sign
        values[index] = sign * np.sqrt(current)
    return values


def _cerveny_crosses_branch(previous: complex, current: complex, *, wkb: bool) -> bool:
    """Return whether the AT Cerveny square-root convention changes sign."""
    if wkb:
        return (previous.real < 0.0 <= current.real) or (previous.real > 0.0 >= current.real)
    return current.real < 0.0 and (
        (previous.imag < 0.0 <= current.imag) or (previous.imag > 0.0 >= current.imag)
    )


def _cerveny_interpolated_sqrt_q(
    q_start: complex,
    q_value: complex,
    sqrt_q_start: complex,
    width: str,
) -> complex:
    """Evaluate ``sqrt(q)`` at an interpolated point with AT's branch sign.

    AT interpolates ``q`` and then applies its branch-cut rule.  Interpolating
    already square-rooted endpoint values is not equivalent near a caustic.
    """
    principal_start = np.sqrt(q_start)
    if abs(principal_start) <= 1.0e-30:
        branch_sign = 1.0
    else:
        branch_sign = 1.0 if (sqrt_q_start / principal_start).real >= 0.0 else -1.0
    if _cerveny_crosses_branch(q_start, q_value, wkb=width.upper() == "W"):
        branch_sign = -branch_sign
    return branch_sign * np.sqrt(q_value)


def _cerveny_hermite(distance: float, radius: float) -> float:
    absolute_distance = abs(distance)
    if absolute_distance <= radius:
        return 1.0
    outer_radius = 2.0 * radius
    if absolute_distance >= outer_radius or radius <= 0.0:
        return 0.0
    u = (absolute_distance - radius) / radius
    return (1.0 + 2.0 * u) * (1.0 - u) ** 2


def compute_pressure_field_cerveny_ray_centered(
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    ray_r: np.ndarray,
    ray_z: np.ndarray,
    ray_c: np.ndarray,
    ray_tau: np.ndarray,
    ray_p: np.ndarray,
    ray_q: np.ndarray,
    ray_p_secondary: np.ndarray,
    ray_q_secondary: np.ndarray,
    ray_amp: np.ndarray,
    ray_phase: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float,
    c_src: float,
    d_alpha: float,
    *,
    width: str = "M",
    epsilon_multiplier: float = 1.0,
    loop_range_km: float = 25.0,
    beam_window: int = 5,
    num_images: int = 1,
    component: str = "P",
    source_dc_dz: float = 0.0,
    surface_depth: float = 0.0,
    bottom_depth: float = 0.0,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
    coherent: bool = True,
    semicoherent: bool = False,
    source_depth: float = 0.0,
    return_intensity: bool = False,
    ray_xi: np.ndarray | None = None,
    ray_zeta: np.ndarray | None = None,
    ray_top_bnc: np.ndarray | None = None,
    ray_bot_bnc: np.ndarray | None = None,
    reflection_phase_in_amplitude: bool = False,
) -> np.ndarray:
    """Sum 2-D AT-style Cerveny beams in ray-centered coordinates.

    The dynamic field uses the two real fundamental ``p/q`` solutions from
    tracing.  Their complex linear combination remains finite through a
    caustic, unlike the geometric Gaussian kernels.
    """
    if coherent and (return_intensity or semicoherent):
        raise ValueError("Cerveny intensity/source weighting requires coherent=False")
    if (ray_xi is None) != (ray_zeta is None):
        raise ValueError("Cerveny ray-centered directions require both xi and zeta")
    if ray_xi is not None and (ray_xi.shape != ray_r.shape or ray_zeta.shape != ray_r.shape):
        raise ValueError("Cerveny direction arrays must match ray coordinates")
    if (ray_top_bnc is None) != (ray_bot_bnc is None):
        raise ValueError("Cerveny reflection counts require both top and bottom arrays")
    if num_images < 1 or num_images > 3:
        raise ValueError("Cerveny image count must be between 1 and 3")
    if beam_window < 1:
        raise ValueError("Cerveny beam window must be positive")
    component = component.upper()
    if component not in {"P", "V", "H"}:
        raise ValueError("Cerveny component must be one of 'P', 'V', or 'H'")

    r_grid = np.asarray(r_grid, dtype=np.float64)
    z_grid = np.asarray(z_grid, dtype=np.float64)
    field = np.zeros((r_grid.size, z_grid.size), dtype=np.complex128)
    omega = 2.0 * np.pi * freq

    for iray, npts_raw in enumerate(ray_npts):
        npts = int(npts_raw)
        if npts < 2:
            continue
        alpha = float(ray_alphas[iray])
        source_factor = np.sqrt(2.) * abs(np.sin(omega*source_depth*np.sin(alpha)/c_src)) if semicoherent else 1.
        epsilon = cerveny_epsilon(
            width=width,
            frequency=freq,
            c_src=c_src,
            d_alpha=d_alpha,
            loop_range_km=loop_range_km,
            epsilon_multiplier=epsilon_multiplier,
            launch_angle_rad=alpha,
            source_dc_dz=source_dc_dz,
        )
        p_values = ray_p[iray, :npts] + epsilon * ray_p_secondary[iray, :npts]
        q_values = ray_q[iray, :npts] + epsilon * ray_q_secondary[iray, :npts]
        valid = np.abs(q_values) > 1.0e-30
        if not np.any(valid):
            continue
        sqrt_q = _cerveny_branch_sqrt(q_values, width)
        gamma_values = np.zeros(npts, dtype=np.complex128)
        gamma_values[valid] = p_values[valid] / q_values[valid]
        ratio = 1.0 if line_source else np.sqrt(abs(np.cos(alpha)))

        for image in range(1, num_images + 1):
            polarity = -1.0 if image == 2 else 1.0
            normal_range_sign = -1.0 if image == 2 else 1.0
            for segment in range(2, npts):
                if ray_top_bnc is not None and (ray_top_bnc[iray, segment] != ray_top_bnc[iray, segment-1] or
                                               ray_bot_bnc[iray, segment] != ray_bot_bnc[iray, segment-1]):
                    continue
                c0 = ray_c[iray, segment - 1]
                c1 = ray_c[iray, segment]
                if c0 <= 0.0 or c1 <= 0.0:
                    continue
                tangent_r0 = (ray_r[iray, segment - 1] - ray_r[iray, segment - 2])
                tangent_z0 = (ray_z[iray, segment - 1] - ray_z[iray, segment - 2])
                tangent_r1 = ray_r[iray, segment] - ray_r[iray, segment - 1]
                tangent_z1 = ray_z[iray, segment] - ray_z[iray, segment - 1]
                length0 = np.hypot(tangent_r0, tangent_z0)
                length1 = np.hypot(tangent_r1, tangent_z1)
                if length1 <= 1.0e-20 or (ray_xi is None and length0 <= 1.0e-20):
                    continue
                if ray_xi is not None:
                    normal_z0 = -ray_xi[iray, segment-1]*c0
                    normal_r0 = normal_range_sign*ray_zeta[iray, segment-1]*c0
                    normal_z1 = -ray_xi[iray, segment]*c1
                    normal_r1 = normal_range_sign*ray_zeta[iray, segment]*c1
                else:
                    normal_z0 = -tangent_r0 / length0
                    normal_r0 = normal_range_sign * tangent_z0 / length0
                    normal_z1 = -tangent_r1 / length1
                    normal_r1 = normal_range_sign * tangent_z1 / length1

                for iz, z_receiver in enumerate(z_grid):
                    z0 = ray_z[iray, segment - 1]
                    z1 = ray_z[iray, segment]
                    if image == 2:
                        z0 = 2.0 * surface_depth - z0
                        z1 = 2.0 * surface_depth - z1
                    elif image == 3:
                        z0 = 2.0 * bottom_depth - z0
                        z1 = 2.0 * bottom_depth - z1
                    if abs(normal_z0) <= 1.0e-15 or abs(normal_z1) <= 1.0e-15:
                        continue
                    n0 = (z_receiver - z0) / normal_z0
                    n1 = (z_receiver - z1) / normal_z1
                    r0 = ray_r[iray, segment - 1] + n0 * normal_r0
                    r1 = ray_r[iray, segment] + n1 * normal_r1
                    if abs(r1 - r0) <= 1.0e-12:
                        continue
                    lower = min(r0, r1)
                    upper = max(r0, r1)
                    indices = np.flatnonzero((r_grid > lower) & (r_grid <= upper))
                    for ir in indices:
                        weight = (r_grid[ir] - r0) / (r1 - r0)
                        n = n0 + weight * (n1 - n0)
                        q = q_values[segment - 1] + weight * (q_values[segment] - q_values[segment - 1])
                        gamma = gamma_values[segment - 1] + weight * (gamma_values[segment] - gamma_values[segment - 1])
                        if q == 0.0 or gamma.imag > 0.0:
                            continue
                        window_value = -0.5 * omega * gamma.imag * n * n
                        if window_value >= beam_window * beam_window:
                            continue
                        sqrt_q_local = _cerveny_interpolated_sqrt_q(
                            q_values[segment - 1], q, sqrt_q[segment - 1], width
                        )
                        if abs(sqrt_q_local) <= 1.0e-30:
                            continue
                        c = c0 + weight * (c1 - c0)
                        tau = ray_tau[iray, segment - 1] + weight * (ray_tau[iray, segment] - ray_tau[iray, segment - 1])
                        phase = 0. if reflection_phase_in_amplitude else ray_phase[iray, segment]
                        contribution = ratio * ray_amp[iray, segment]
                        contribution *= np.sqrt(c * abs(epsilon)) / sqrt_q_local
                        contribution *= np.exp(-1j * (omega * (tau + 0.5 * gamma * n * n) - phase))
                        if component != "P":
                            tangent_r = tangent_r1 / length1
                            tangent_z = tangent_z1 / length1
                            if ray_xi is not None:
                                tangent_r = ray_xi[iray, segment]*c
                                tangent_z = ray_zeta[iray, segment]*c
                            p_normal = -1j * omega * gamma * n * contribution
                            p_tangent = -1j * omega / c * contribution
                            if component == "V":
                                contribution = p_normal * tangent_r + p_tangent * tangent_z
                            else:
                                contribution = -p_normal * tangent_z + p_tangent * tangent_r
                        window_weight = _cerveny_hermite(n, 30.0 * c / freq)
                        contribution *= polarity
                        if volume_attenuation_db_per_km > 0.0:
                            contribution *= 10.0 ** (-volume_attenuation_db_per_km * r_grid[ir] / 20000.0)
                        contribution *= source_factor
                        if coherent:
                            field[ir, iz] += window_weight * contribution
                        else:
                            field[ir, iz] += window_weight * abs(contribution) ** 2

    if not coherent:
        field = np.sqrt(np.maximum(field.real, 0.0)).astype(np.complex128)
    scale = -d_alpha * np.sqrt(freq) / c_src
    for ir, distance in enumerate(r_grid):
        if line_source:
            field[ir, :] *= -4.0 * np.sqrt(np.pi) * scale
        elif distance == 0.0:
            field[ir, :] = 0.0
        else:
            field[ir, :] *= scale / np.sqrt(abs(distance))
    return np.abs(field)**2 if return_intensity else field


def compute_tl_field_cerveny_ray_centered(*args, **kwargs) -> np.ndarray:
    pressure = compute_pressure_field_cerveny_ray_centered(*args, **kwargs)
    pressure_abs = np.abs(pressure)
    tl = -20.0 * np.log10(np.maximum(pressure_abs, 1.0e-15))
    tl[pressure_abs < 1.0e-15] = 120.0
    return tl


def compute_pressure_field_cerveny_cartesian(
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    ray_r: np.ndarray,
    ray_z: np.ndarray,
    ray_c: np.ndarray,
    ray_tau: np.ndarray,
    ray_xi: np.ndarray,
    ray_zeta: np.ndarray,
    ray_p: np.ndarray,
    ray_q: np.ndarray,
    ray_p_secondary: np.ndarray,
    ray_q_secondary: np.ndarray,
    ray_dc_dr: np.ndarray,
    ray_dc_dz: np.ndarray,
    ray_amp: np.ndarray,
    ray_phase: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float,
    c_src: float,
    d_alpha: float,
    *,
    width: str = "M",
    epsilon_multiplier: float = 1.0,
    loop_range_km: float = 25.0,
    beam_window: int = 5,
    num_images: int = 1,
    component: str = "P",
    source_dc_dz: float = 0.0,
    surface_depth: float = 0.0,
    bottom_depth: float = 0.0,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
    coherent: bool = True,
    semicoherent: bool = False,
    source_depth: float = 0.0,
    return_intensity: bool = False,
    ray_top_bnc: np.ndarray | None = None,
    ray_bot_bnc: np.ndarray | None = None,
    reflection_phase_in_amplitude: bool = False,
) -> np.ndarray:
    """Sum 2-D AT-style Cerveny beams in Cartesian coordinates."""
    if coherent and (return_intensity or semicoherent):
        raise ValueError("Cerveny intensity/source weighting requires coherent=False")
    if num_images < 1 or num_images > 3:
        raise ValueError("Cerveny image count must be between 1 and 3")
    if beam_window < 1:
        raise ValueError("Cerveny beam window must be positive")
    component = component.upper()
    if component not in {"P", "V", "H"}:
        raise ValueError("Cerveny component must be one of 'P', 'V', or 'H'")
    # AT's InfluenceCervenyCart reads Beam%Component but does not apply the
    # V/H projection used by its ray-centered kernel.  Preserve that runtime
    # contract here: all accepted components share the Cartesian field.
    if (ray_top_bnc is None) != (ray_bot_bnc is None):
        raise ValueError("Cerveny reflection counts require both top and bottom arrays")

    r_grid = np.asarray(r_grid, dtype=np.float64)
    z_grid = np.asarray(z_grid, dtype=np.float64)
    field = np.zeros((r_grid.size, z_grid.size), dtype=np.complex128)
    omega = 2.0 * np.pi * freq

    for iray, npts_raw in enumerate(ray_npts):
        npts = int(npts_raw)
        if npts < 3:
            continue
        alpha = float(ray_alphas[iray])
        source_factor = np.sqrt(2.) * abs(np.sin(omega*source_depth*np.sin(alpha)/c_src)) if semicoherent else 1.
        epsilon = cerveny_epsilon(
            width=width,
            frequency=freq,
            c_src=c_src,
            d_alpha=d_alpha,
            loop_range_km=loop_range_km,
            epsilon_multiplier=epsilon_multiplier,
            launch_angle_rad=alpha,
            source_dc_dz=source_dc_dz,
        )
        p_values = ray_p[iray, :npts] + epsilon * ray_p_secondary[iray, :npts]
        q_values = ray_q[iray, :npts] + epsilon * ray_q_secondary[iray, :npts]
        valid = np.abs(q_values) > 1.0e-30
        if not np.any(valid):
            continue
        sqrt_q = _cerveny_branch_sqrt(q_values, width)
        gamma_values = np.zeros(npts, dtype=np.complex128)
        for point in range(1, npts):
            dr = ray_r[iray, point] - ray_r[iray, point - 1]
            dz = ray_z[iray, point] - ray_z[iray, point - 1]
            length = np.hypot(dr, dz)
            if length <= 1.0e-20 or not valid[point]:
                continue
            tangent_r = ray_xi[iray, point] * ray_c[iray, point]
            tangent_z = ray_zeta[iray, point] * ray_c[iray, point]
            normal_r = tangent_z
            normal_z = -tangent_r
            c = ray_c[iray, point]
            if c <= 0.0:
                continue
            cs = ray_dc_dr[iray, point] * tangent_r + ray_dc_dz[iray, point] * tangent_z
            cn = ray_dc_dr[iray, point] * normal_r + ray_dc_dz[iray, point] * normal_z
            gamma_values[point] = 0.5 * (
                (p_values[point] / q_values[point]) * tangent_r * tangent_r
                + 2.0 * cn / (c * c) * tangent_z * tangent_r
                - cs / (c * c) * tangent_z * tangent_z
            )

        ratio = 1.0 if line_source else np.sqrt(abs(np.cos(alpha)))
        for segment in range(2, npts):
            if ray_top_bnc is not None and (ray_top_bnc[iray, segment] != ray_top_bnc[iray, segment-1] or
                                           ray_bot_bnc[iray, segment] != ray_bot_bnc[iray, segment-1]):
                continue
            r0 = ray_r[iray, segment - 1]
            r1 = ray_r[iray, segment]
            if abs(r1 - r0) <= 1.0e-12:
                continue
            lower = min(r0, r1)
            upper = max(r0, r1)
            range_indices = np.flatnonzero((r_grid > lower) & (r_grid <= upper))
            if range_indices.size == 0:
                continue
            for ir in range_indices:
                weight = (r_grid[ir] - r0) / (r1 - r0)
                c = ray_c[iray, segment - 1] + weight * (ray_c[iray, segment] - ray_c[iray, segment - 1])
                if c <= 0.0:
                    continue
                ray_z_value = ray_z[iray, segment - 1] + weight * (ray_z[iray, segment] - ray_z[iray, segment - 1])
                slowness_z = ray_zeta[iray, segment - 1] + weight * (
                    ray_zeta[iray, segment] - ray_zeta[iray, segment - 1]
                )
                tau = ray_tau[iray, segment - 1] + weight * (ray_tau[iray, segment] - ray_tau[iray, segment - 1])
                q = q_values[segment - 1] + weight * (q_values[segment] - q_values[segment - 1])
                gamma = gamma_values[segment - 1] + weight * (gamma_values[segment] - gamma_values[segment - 1])
                sqrt_q_local = _cerveny_interpolated_sqrt_q(
                    q_values[segment - 1], q, sqrt_q[segment - 1], width
                )
                if abs(sqrt_q_local) <= 1.0e-30 or gamma.imag > 0.0:
                    continue
                const = ratio * np.sqrt(c * abs(epsilon)) / sqrt_q_local
                for iz, z_receiver in enumerate(z_grid):
                    contribution = 0.0j
                    for image in range(1, num_images + 1):
                        if image == 1:
                            delta_z = z_receiver - ray_z_value
                            polarity = 1.0
                        elif image == 2:
                            delta_z = -z_receiver + 2.0 * surface_depth - ray_z_value
                            polarity = -1.0
                        else:
                            delta_z = -z_receiver + 2.0 * bottom_depth - ray_z_value
                            polarity = 1.0
                        if -omega * gamma.imag * delta_z * delta_z >= beam_window * beam_window:
                            continue
                        phase = omega * (tau + slowness_z * delta_z + gamma * delta_z * delta_z)
                        if not reflection_phase_in_amplitude:
                            phase -= ray_phase[iray, segment]
                        contribution += polarity * ray_amp[iray, segment] * _cerveny_hermite(delta_z, 30.0 * c / freq) * np.exp(-1j * phase)
                    if volume_attenuation_db_per_km > 0.0:
                        contribution *= 10.0 ** (-volume_attenuation_db_per_km * r_grid[ir] / 20000.0)
                    scaled_contribution = source_factor * const * contribution
                    if coherent:
                        field[ir, iz] += scaled_contribution
                    else:
                        field[ir, iz] += abs(scaled_contribution) ** 2

    if not coherent:
        field = np.sqrt(np.maximum(field.real, 0.0)).astype(np.complex128)
    scale = -d_alpha * np.sqrt(freq) / c_src
    for ir, distance in enumerate(r_grid):
        if line_source:
            field[ir, :] *= -4.0 * np.sqrt(np.pi) * scale
        elif distance == 0.0:
            field[ir, :] = 0.0
        else:
            field[ir, :] *= scale / np.sqrt(abs(distance))
    return np.abs(field)**2 if return_intensity else field


def compute_tl_field_cerveny_cartesian(*args, **kwargs) -> np.ndarray:
    pressure = compute_pressure_field_cerveny_cartesian(*args, **kwargs)
    pressure_abs = np.abs(pressure)
    tl = -20.0 * np.log10(np.maximum(pressure_abs, 1.0e-15))
    tl[pressure_abs < 1.0e-15] = 120.0
    return tl


@njit(fastmath=True)
def compute_tl_field_coherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    field_real, field_imag, field_incoh = compute_gaussian_fields(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        True,
        use_thorp,
        False,
        0.0,
        line_source,
        volume_attenuation_db_per_km,
    )
    return gaussian_fields_to_tl(r_grid, field_real, field_imag, field_incoh, True, line_source)


@njit(fastmath=True)
def compute_pressure_field_coherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    field_real, field_imag, _ = compute_gaussian_fields(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        True,
        use_thorp,
        False,
        0.0,
        line_source,
        volume_attenuation_db_per_km,
    )
    return field_real + 1j * field_imag


@njit(fastmath=True)
def compute_tl_field_hat_coherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    pressure = compute_hat_pressure_field_coherent(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        use_thorp,
        line_source,
        volume_attenuation_db_per_km,
    )
    p_abs = np.abs(pressure)
    TL = np.zeros((len(r_grid), len(z_grid)))
    for ir in range(len(r_grid)):
        for iz in range(len(z_grid)):
            if p_abs[ir, iz] < 1.0e-15:
                TL[ir, iz] = 120.0
            else:
                TL[ir, iz] = -20.0 * np.log10(p_abs[ir, iz])
    return TL


@njit(fastmath=True)
def compute_hat_pressure_field_coherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    """Compute AT ``InfluenceGeoHatCart`` style coherent pressure."""

    n_r = len(r_grid)
    n_z = len(z_grid)
    n_rays = len(ray_npts)
    omega = 2.0 * np.pi * freq
    freq_khz = freq / 1000.0
    pi = np.pi

    pressure = np.zeros((n_r, n_z), dtype=np.complex128)
    q0 = c_src / d_alpha

    alpha_volume = volume_attenuation_db_per_km
    if use_thorp:
        f2 = freq_khz * freq_khz
        alpha_volume = 0.11 * f2 / (1.0 + f2) + 44.0 * f2 / (4100.0 + f2) + 0.0003 * f2 + 0.0033

    for iray in range(n_rays):
        npts = ray_npts[iray]
        if npts < 2:
            continue

        alpha_rad = ray_alphas[iray]
        ratio1 = np.sqrt(abs(np.cos(alpha_rad))) if not line_source else 1.0
        phase_caustic = 0.0
        q_old = ray_q[iray, 0]
        r_a = ray_r[iray, 0]

        for i in range(1, npts):
            r_b = ray_r[iray, i]
            r1 = ray_r[iray, i - 1]
            z1 = ray_z[iray, i - 1]
            r2 = ray_r[iray, i]
            z2 = ray_z[iray, i]

            dr_seg = r2 - r1
            dz_seg = z2 - z1
            rlen_sq = dr_seg * dr_seg + dz_seg * dz_seg
            if rlen_sq < 1.0e-30:
                continue
            rlen = np.sqrt(rlen_sq)
            rayt_r = dr_seg / rlen
            rayt_z = dz_seg / rlen
            rayn_r = -rayt_z
            rayn_z = rayt_r

            dqds = ray_q[iray, i] - ray_q[iray, i - 1]
            dtau = ray_tau[iray, i] - ray_tau[iray, i - 1]
            q = ray_q[iray, i - 1]
            if (q <= 0.0 and q_old > 0.0) or (q >= 0.0 and q_old < 0.0):
                phase_caustic += pi / 2.0
            q_old = q

            if abs(rayt_r) < 1.0e-12:
                continue

            radius_max = max(abs(ray_q[iray, i - 1]), abs(ray_q[iray, i])) / q0 / abs(rayt_r)
            if radius_max <= 0.0:
                continue

            if abs(rayt_r) > 0.5:
                z_lo = min(z1, z2) - radius_max
                z_hi = max(z1, z2) + radius_max
            else:
                z_lo = z_grid[0]
                z_hi = z_grid[-1]

            r_seg_min = min(r_a, r_b)
            r_seg_max = max(r_a, r_b)

            for ir_g in range(n_r):
                r_rcv = r_grid[ir_g]
                if r_rcv < r_seg_min or r_rcv >= r_seg_max:
                    continue

                for iz_g in range(n_z):
                    z_rcv = z_grid[iz_g]
                    if z_rcv < z_lo or z_rcv > z_hi:
                        continue

                    dx_r = r_rcv - r1
                    dx_z = z_rcv - z1
                    s = (dx_r * rayt_r + dx_z * rayt_z) / rlen
                    n_dist = abs(dx_r * rayn_r + dx_z * rayn_z)
                    q_interp = ray_q[iray, i - 1] + s * dqds
                    radius = abs(q_interp / q0)
                    if radius <= 0.0 or n_dist >= radius:
                        continue

                    tau_interp = ray_tau[iray, i - 1] + s * dtau
                    const = ratio1 * np.sqrt(ray_c[iray, i] / abs(q_interp))
                    w_hat = (radius - n_dist) / radius
                    amp_r = ray_amp[iray, i].real
                    amp_i = ray_amp[iray, i].imag

                    beam_amp = const * w_hat
                    beam_amp *= np.exp(omega * tau_interp.imag)
                    if alpha_volume > 0.0:
                        absorption_gain = 10.0 ** (-alpha_volume * r_rcv / 20000.0)
                        beam_amp *= absorption_gain

                    phase_int = phase_caustic
                    if (q_interp <= 0.0 and q_old > 0.0) or (q_interp >= 0.0 and q_old < 0.0):
                        phase_int += pi / 2.0
                    phase_total = omega * tau_interp.real - phase_int

                    p_real = beam_amp * np.cos(phase_total)
                    p_imag = -beam_amp * np.sin(phase_total)
                    pr = p_real * amp_r - p_imag * amp_i
                    pi_val = p_real * amp_i + p_imag * amp_r

                    if line_source:
                        scale = 4.0 * np.sqrt(pi)
                    elif abs(r_rcv) > 1.0:
                        scale = -1.0 / np.sqrt(abs(r_rcv))
                    else:
                        scale = 0.0
                    pressure[ir_g, iz_g] += (pr + 1j * pi_val) * scale

            r_a = r_b

    return pressure


@njit(fastmath=True)
def compute_tl_field_incoherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    field_real, field_imag, field_incoh = compute_gaussian_fields(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        False,
        use_thorp,
        False,
        0.0,
        line_source,
        volume_attenuation_db_per_km,
    )
    return gaussian_fields_to_tl(r_grid, field_real, field_imag, field_incoh, False, line_source)


@njit(fastmath=True)
def compute_tl_field_semicoherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    source_depth: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    field_real, field_imag, field_incoh = compute_gaussian_fields(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        False,
        use_thorp,
        True,
        source_depth,
        line_source,
        volume_attenuation_db_per_km,
    )
    return gaussian_fields_to_tl(r_grid, field_real, field_imag, field_incoh, False, line_source)


@njit(fastmath=True)
def compute_pressure_field_simple_gaussian_coherent(
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    ray_r: np.ndarray,
    ray_z: np.ndarray,
    ray_tau: np.ndarray,
    ray_amp: np.ndarray,
    ray_phase: np.ndarray,
    ray_q: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float,
    c_src: float,
    d_alpha: float,
    step_size: float,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
    reflection_phase_in_amplitude: bool = False,
) -> np.ndarray:
    """Compute AT ``InfluenceSGB`` style coherent simple Gaussian beams."""

    n_r = len(r_grid)
    n_z = len(z_grid)
    n_rays = len(ray_npts)
    omega = 2.0 * np.pi * freq
    beta = 0.98
    a_beam = -4.0 * np.log(beta) / (d_alpha * d_alpha)
    cn = d_alpha * np.sqrt(a_beam / np.pi)
    pressure = np.zeros((n_r, n_z), dtype=np.complex128)

    for iray in range(n_rays):
        npts = ray_npts[iray]
        if npts < 2:
            continue

        alpha = ray_alphas[iray]
        ratio1 = 1.0 if line_source else np.sqrt(np.cos(alpha))
        phase = 0.0
        q_old = 1.0
        r_a = ray_r[iray, 0]

        for i in range(1, npts):
            r_b = ray_r[iray, i]
            q_prev = ray_q[iray, i - 1]
            if (q_prev < 0.0 and q_old >= 0.0) or (q_prev > 0.0 and q_old <= 0.0):
                phase += np.pi / 2.0
            q_old = q_prev

            if abs(r_b - r_a) <= 1000.0 * np.spacing(r_a):
                r_a = r_b
                continue

            r_seg_min = min(r_a, r_b)
            r_seg_max = max(r_a, r_b)
            for ir_g in range(n_r):
                r_rcv = r_grid[ir_g]
                if r_rcv < r_seg_min or r_rcv > r_seg_max or r_b <= r_rcv:
                    continue

                w = (r_rcv - r_a) / (r_b - r_a)
                x_z = ray_z[iray, i - 1] + w * (ray_z[iray, i] - ray_z[iray, i - 1])
                q_interp = ray_q[iray, i - 1] + w * (ray_q[iray, i] - ray_q[iray, i - 1])
                tau_interp = ray_tau[iray, i - 1] + w * (ray_tau[iray, i] - ray_tau[iray, i - 1])
                sint = i * step_size + w * step_size

                if (q_interp < 0.0 and q_old >= 0.0) or (q_interp > 0.0 and q_old <= 0.0):
                    phase += np.pi / 2.0

                dr_seg = ray_r[iray, i] - ray_r[iray, i - 1]
                dz_seg = ray_z[iray, i] - ray_z[iray, i - 1]
                seg_len = np.sqrt(dr_seg * dr_seg + dz_seg * dz_seg)
                if seg_len <= 0.0:
                    continue
                rayt_z = dz_seg / seg_len

                for iz_g in range(n_z):
                    delta_z = z_grid[iz_g] - x_z
                    cpa = abs(delta_z * (r_b - r_a)) / seg_len
                    ds_sq = delta_z * delta_z - cpa * cpa
                    ds = np.sqrt(max(0.0, ds_sq))
                    sx1 = sint + ds
                    if sx1 <= 0.0:
                        continue

                    theta = np.arctan(cpa / sx1)
                    delay = tau_interp + rayt_z * delta_z / c_src
                    phase_total = omega * delay - (0. if reflection_phase_in_amplitude else ray_phase[iray, i]) - phase
                    contrib = ratio1 * cn * ray_amp[iray, i]
                    contrib *= np.exp(-a_beam * theta * theta - 1j * phase_total) / np.sqrt(sx1)
                    if volume_attenuation_db_per_km > 0.0:
                        contrib *= 10.0 ** (-volume_attenuation_db_per_km * r_rcv / 20000.0)
                    pressure[ir_g, iz_g] += contrib

                q_old = q_interp
            r_a = r_b

    for ir_g in range(n_r):
        r_rcv = abs(r_grid[ir_g])
        if line_source:
            scale = 4.0 * np.sqrt(np.pi)
        elif r_rcv > 0.0:
            scale = -1.0 / np.sqrt(r_rcv)
        else:
            scale = 0.0
        pressure[ir_g] *= scale
    return pressure


@njit(fastmath=True)
def compute_tl_field_simple_gaussian_coherent(
    r_grid, z_grid, ray_r, ray_z, ray_tau, ray_amp, ray_phase, ray_q,
    ray_npts, ray_alphas, freq, c_src, d_alpha, step_size,
    line_source=False, volume_attenuation_db_per_km=0.,
):
    """Preserve the legacy TL entry point over the raw SGB pressure kernel."""
    pressure = compute_pressure_field_simple_gaussian_coherent(
        r_grid, z_grid, ray_r, ray_z, ray_tau, ray_amp, ray_phase, ray_q,
        ray_npts, ray_alphas, freq, c_src, d_alpha, step_size, line_source,
        volume_attenuation_db_per_km)
    magnitude = np.abs(pressure)
    tl = -20.*np.log10(np.maximum(magnitude, 1e-15))
    for ir in range(len(r_grid)):
        for iz in range(len(z_grid)):
            if magnitude[ir, iz] < 1e-15:
                tl[ir, iz] = 120.
    return tl


@njit(fastmath=True)
def compute_tl_field_hat_incoherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    field_incoh = compute_hat_intensity_field(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        use_thorp,
        False,
        0.0,
        line_source,
        volume_attenuation_db_per_km,
    )
    return intensity_field_to_tl(r_grid, field_incoh, line_source)


@njit(fastmath=True)
def compute_tl_field_hat_semicoherent(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    source_depth: float,
    use_thorp: bool = False,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    field_incoh = compute_hat_intensity_field(
        r_grid, z_grid,
        ray_r, ray_z,
        ray_c, ray_tau,
        ray_q,
        ray_amp,
        ray_npts,
        ray_alphas,
        freq, c_src,
        d_alpha,
        use_thorp,
        True,
        source_depth,
        line_source,
        volume_attenuation_db_per_km,
    )
    return intensity_field_to_tl(r_grid, field_incoh, line_source)


@njit(fastmath=True)
def compute_hat_intensity_field(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    use_thorp: bool = False,
    semicoherent: bool = False,
    source_depth: float = 0.0,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    n_r = len(r_grid)
    n_z = len(z_grid)
    n_rays = len(ray_npts)
    omega = 2.0 * np.pi * freq
    freq_khz = freq / 1000.0

    field_incoh = np.zeros((n_r, n_z))
    q0 = c_src / d_alpha

    alpha_volume = volume_attenuation_db_per_km
    if use_thorp:
        f2 = freq_khz * freq_khz
        alpha_volume = 0.11 * f2 / (1.0 + f2) + 44.0 * f2 / (4100.0 + f2) + 0.0003 * f2 + 0.0033

    for iray in range(n_rays):
        npts = ray_npts[iray]
        if npts < 2:
            continue

        alpha_rad = ray_alphas[iray]
        ratio1 = 1.0 if line_source else np.sqrt(abs(np.cos(alpha_rad)))
        source_factor = 1.0
        if semicoherent:
            source_factor = np.sqrt(2.0) * abs(np.sin(omega * source_depth * np.sin(alpha_rad) / c_src))

        q_old = ray_q[iray, 0]
        r_a = ray_r[iray, 0]

        for i in range(1, npts):
            r_b = ray_r[iray, i]
            r1 = ray_r[iray, i - 1]
            z1 = ray_z[iray, i - 1]
            r2 = ray_r[iray, i]
            z2 = ray_z[iray, i]

            dr_seg = r2 - r1
            dz_seg = z2 - z1
            rlen_sq = dr_seg * dr_seg + dz_seg * dz_seg
            if rlen_sq < 1e-30:
                continue
            rlen = np.sqrt(rlen_sq)
            rayt_r = dr_seg / rlen
            rayt_z = dz_seg / rlen
            rayn_r = -rayt_z
            rayn_z = rayt_r

            dqds = ray_q[iray, i] - ray_q[iray, i - 1]
            q = ray_q[iray, i - 1]
            q_old = q

            if abs(rayt_r) < 1e-12:
                continue

            radius_max = max(abs(ray_q[iray, i - 1]), abs(ray_q[iray, i])) / q0 / abs(rayt_r)
            if radius_max <= 0.0:
                continue

            if abs(rayt_r) > 0.5:
                z_lo = min(z1, z2) - radius_max
                z_hi = max(z1, z2) + radius_max
            else:
                z_lo = z_grid[0]
                z_hi = z_grid[-1]

            r_seg_min = min(r_a, r_b)
            r_seg_max = max(r_a, r_b)

            for ir_g in range(n_r):
                r_rcv = r_grid[ir_g]
                if r_rcv < r_seg_min or r_rcv >= r_seg_max:
                    continue

                for iz_g in range(n_z):
                    z_rcv = z_grid[iz_g]
                    if z_rcv < z_lo or z_rcv > z_hi:
                        continue

                    dx_r = r_rcv - r1
                    dx_z = z_rcv - z1
                    s = (dx_r * rayt_r + dx_z * rayt_z) / rlen
                    n_dist = abs(dx_r * rayn_r + dx_z * rayn_z)
                    q_interp = ray_q[iray, i - 1] + s * dqds
                    radius = abs(q_interp / q0)
                    if radius <= 0.0 or n_dist >= radius:
                        continue

                    amp_abs_sq = ray_amp[iray, i].real * ray_amp[iray, i].real
                    amp_abs_sq += ray_amp[iray, i].imag * ray_amp[iray, i].imag
                    amp_abs_sq *= source_factor * source_factor
                    tau_interp = ray_tau[iray, i - 1] + s * (ray_tau[iray, i] - ray_tau[iray, i - 1])
                    amp_abs_sq *= np.exp(2.0 * omega * tau_interp.imag)
                    const_sq = ratio1 * ratio1 * ray_c[iray, i] / abs(q_interp) * amp_abs_sq
                    w_hat = (radius - n_dist) / radius

                    if alpha_volume > 0.0:
                        absorption_gain = 10.0 ** (-alpha_volume * r_rcv / 20000.0)
                        const_sq *= absorption_gain * absorption_gain

                    field_incoh[ir_g, iz_g] += const_sq * w_hat

            r_a = r_b

    return field_incoh


@njit(fastmath=False)
def compute_geometric_hat_ray_centered_field(
    r_grid, z_grid, ray_r, ray_z, ray_c, ray_tau, ray_q, ray_amp,
    ray_npts, ray_alphas, freq, c_src, d_alpha, ray_xi, ray_zeta,
    coherent=True, semicoherent=False, source_depth=0., line_source=False,
):
    """Project ray normals onto receiver depth lines; return scaled C/I/S fields.

    I/S use a complex container with exactly zero imaginary part internally.
    The hat weight is applied once to power, not squared as a pressure weight.
    Reflection phase is already part of ray_amp.
    """
    if coherent and semicoherent:
        raise ValueError("A coherent hat field cannot use semicoherent addition")
    field = np.zeros((len(r_grid), len(z_grid)), dtype=np.complex128)
    q0 = c_src / d_alpha
    omega = 2.*np.pi*freq
    for iray in range(len(ray_npts)):
        npts = ray_npts[iray]
        ratio = 1. if line_source else np.sqrt(abs(np.cos(ray_alphas[iray])))
        source_factor = np.sqrt(2.)*abs(np.sin(omega*source_depth*np.sin(ray_alphas[iray])/c_src)) if semicoherent else 1.
        phase = 0.
        q_old = ray_q[iray, 0]
        for segment in range(1, npts):
            q_start = ray_q[iray, segment-1]
            if (q_start <= 0. and q_old > 0.) or (q_start >= 0. and q_old < 0.):
                phase += np.pi/2.
            q_old = q_start
            physical_dr = ray_r[iray, segment]-ray_r[iray, segment-1]
            if _duplicate_segment_2d(abs(physical_dr), ray_r[iray, segment-1]):
                continue
            nz0 = -ray_xi[iray, segment-1]*ray_c[iray, segment-1]
            nz1 = -ray_xi[iray, segment]*ray_c[iray, segment]
            if abs(nz0) < 1e-10 or abs(nz1) < 1e-10:
                continue
            nr0 = ray_zeta[iray, segment-1]*ray_c[iray, segment-1]
            nr1 = ray_zeta[iray, segment]*ray_c[iray, segment]
            for iz in range(len(z_grid)):
                n0 = (z_grid[iz]-ray_z[iray, segment-1])/nz0
                n1 = (z_grid[iz]-ray_z[iray, segment])/nz1
                r0 = ray_r[iray, segment-1]+n0*nr0
                r1 = ray_r[iray, segment]+n1*nr1
                if _duplicate_segment_2d(abs(r1-r0), r0):
                    continue
                tolerance = _range_roundoff_tolerance_2d(r0, r1, npts)
                for ir in range(len(r_grid)):
                    if not _incoming_range_segment_2d(r_grid[ir], r0, r1, tolerance):
                        continue
                    fraction = (r_grid[ir]-r0)/(r1-r0)
                    normal_distance = abs(n0+fraction*(n1-n0))
                    q = q_start+fraction*(ray_q[iray, segment]-q_start)
                    radius = abs(q)/q0
                    if radius <= 0. or normal_distance >= radius:
                        continue
                    weight = 1.-normal_distance/radius
                    tau = ray_tau[iray, segment-1]+fraction*(ray_tau[iray, segment]-ray_tau[iray, segment-1])
                    amplitude = ratio*source_factor*np.sqrt(ray_c[iray, segment]/abs(q))*ray_amp[iray, segment]
                    if coherent:
                        phase_local = phase
                        if (q <= 0. and q_old > 0.) or (q >= 0. and q_old < 0.):
                            phase_local += np.pi/2.
                        field[ir, iz] += amplitude*weight*np.exp(-1j*(omega*tau-phase_local))
                    else:
                        field[ir, iz] += abs(amplitude)**2*weight*np.exp(2.*omega*tau.imag)
    for ir in range(len(r_grid)):
        scale = 4.*np.sqrt(np.pi) if line_source else -1./np.sqrt(abs(r_grid[ir])) if r_grid[ir] != 0. else 0.
        field[ir] *= scale if coherent else scale*scale
    return field


@njit(fastmath=True)
def compute_gaussian_fields(
    r_grid: np.ndarray, z_grid: np.ndarray,
    ray_r: np.ndarray, ray_z: np.ndarray,
    ray_c: np.ndarray, ray_tau: np.ndarray,
    ray_q: np.ndarray,
    ray_amp: np.ndarray,
    ray_npts: np.ndarray,
    ray_alphas: np.ndarray,
    freq: float, c_src: float,
    d_alpha: float,
    coherent: bool,
    use_thorp: bool = False,
    semicoherent: bool = False,
    source_depth: float = 0.0,
    line_source: bool = False,
    volume_attenuation_db_per_km: float = 0.0,
) -> np.ndarray:
    _validate_gaussian_axis_2d(r_grid)
    _validate_gaussian_axis_2d(z_grid)
    n_r = len(r_grid)
    n_z = len(z_grid)
    n_rays = len(ray_npts)
    omega = 2.0 * np.pi * freq
    freq_khz = freq / 1000.0
    pi = np.pi
    beam_window = 4  # AT uses BeamWindow = 4

    field_real = np.zeros((n_r, n_z))
    field_imag = np.zeros((n_r, n_z))
    field_incoh = np.zeros((n_r, n_z))

    q0 = c_src / d_alpha

    alpha_volume = volume_attenuation_db_per_km
    if use_thorp:
        f2 = freq_khz * freq_khz
        alpha_volume = 0.11 * f2 / (1.0 + f2) + 44.0 * f2 / (4100.0 + f2) + 0.0003 * f2 + 0.0033

    for iray in range(n_rays):
        npts = ray_npts[iray]
        if npts < 2:
            continue

        alpha_rad = ray_alphas[iray]
        ratio1 = (1.0 if line_source else np.sqrt(abs(np.cos(alpha_rad)))) / np.sqrt(2.0 * pi)
        source_factor = 1.0
        if semicoherent:
            source_factor = np.sqrt(2.0) * abs(np.sin(omega * source_depth * np.sin(alpha_rad) / c_src))

        phase_caustic = 0.0
        q_old = ray_q[iray, 0]
        range_cursor = ray_r[iray, 0]

        for i in range(1, npts):
            r1 = ray_r[iray, i - 1]
            z1 = ray_z[iray, i - 1]
            r2 = ray_r[iray, i]
            z2 = ray_z[iray, i]

            # Ray segment vector
            dr_seg = r2 - r1
            dz_seg = z2 - z1
            rlen_sq = dr_seg * dr_seg + dz_seg * dz_seg
            if rlen_sq < 1e-30:
                continue
            rlen = np.sqrt(rlen_sq)
            if _duplicate_segment_2d(rlen, r2):
                continue
            q = ray_q[iray, i - 1]
            if (q <= 0.0 and q_old > 0.0) or (q >= 0.0 and q_old < 0.0):
                phase_caustic += pi / 2.0
            q_old = q
            
            # Unit tangent and normal (matching AT L550-551)
            rayt_r = dr_seg / rlen
            rayt_z = dz_seg / rlen
            rayn_r = -rayt_z
            rayn_z = rayt_r

            # Segment quantities for interpolation (matching AT L554-555)
            dqds = ray_q[iray, i] - ray_q[iray, i - 1]
            dtau = ray_tau[iray, i] - ray_tau[iray, i - 1]

            # Beam width at segment level (matching AT L562-565)
            c_seg = ray_c[iray, i - 1]
            lam = c_seg / freq
            sigma_seg = max(abs(ray_q[iray, i - 1]), abs(ray_q[iray, i])) / q0
            if abs(rayt_r) > 1e-10:
                sigma_seg = sigma_seg / abs(rayt_r)  # project onto vertical
            tau_seg = ray_tau[iray, i].real
            if tau_seg < 0:
                tau_seg = 0.0
            sigma_seg = max(sigma_seg, min(0.2 * freq * tau_seg, pi * lam))
            radius_max = beam_window * sigma_seg

            # Depth limits (matching AT L568-574)
            if abs(rayt_r) > 0.5:
                z_lo = min(z1, z2) - radius_max
                z_hi = max(z1, z2) + radius_max
            else:
                z_lo = z_grid[0]
                z_hi = z_grid[-1]

            iz_lo = np.searchsorted(z_grid, z_lo, side="left")
            iz_hi = np.searchsorted(z_grid, z_hi, side="right")

            # Range bracket: which grid points fall in [min(r1,r2), max(r1,r2))?
            r_seg_min = min(range_cursor, r2)
            r_seg_max = max(range_cursor, r2)
            tolerance = _range_roundoff_tolerance_2d(range_cursor, r2, npts)
            ir_lo = np.searchsorted(r_grid, r_seg_min - tolerance, side="left")
            ir_hi = np.searchsorted(r_grid, r_seg_max + tolerance, side="right")

            for ir_g in range(ir_lo, ir_hi):
                r_rcv = r_grid[ir_g]
                if not _incoming_range_segment_2d(r_rcv, range_cursor, r2, tolerance):
                    continue

                for iz_g in range(iz_lo, iz_hi):
                    z_rcv = z_grid[iz_g]

                    # AT L589-590: project receiver onto ray segment
                    dx_r = r_rcv - r1
                    dx_z = z_rcv - z1
                    s = (dx_r * rayt_r + dx_z * rayt_z) / rlen  # proportional dist
                    n_dist = abs(dx_r * rayn_r + dx_z * rayn_z)  # normal dist

                    # AT L591-593: interpolate q, compute sigma
                    q_interp = ray_q[iray, i - 1] + s * dqds
                    sigma = abs(q_interp / q0)
                    # AT 2026 uses the local wavelength only in the receiver
                    # influence floor, not in the preceding segment envelope.
                    sigma1 = max(sigma, min(0.2 * freq * tau_seg / lam, pi * lam))
                    if sigma1 < 1e-12:
                        sigma1 = pi * lam

                    # AT L598: beam window check
                    if n_dist >= beam_window * sigma1:
                        continue

                    # AT L599: interpolated delay
                    tau_interp = ray_tau[iray, i - 1] + s * dtau

                    # AT L604: amplitude constant
                    const = ratio1 * np.sqrt(ray_c[iray, i] / (q0 * sigma1))

                    amp_r = ray_amp[iray, i].real
                    amp_i = ray_amp[iray, i].imag

                    # AT L605: Gaussian decay with sigma ratio
                    W = np.sqrt(sigma / sigma1) if sigma > 0 else 0.0
                    W *= np.exp(-0.5 * (n_dist / sigma1) ** 2)

                    beam_amp = const * W
                    beam_amp *= np.exp(omega * tau_interp.imag)
                    
                    if alpha_volume > 0.0:
                        absorption_gain = 10.0 ** (-alpha_volume * r_rcv / 20000.0)
                        beam_amp *= absorption_gain

                    # AT L610: phase
                    phase_int = phase_caustic
                    # Check for additional caustic at interpolated point
                    if (q_interp <= 0.0 and q_old > 0.0) or (q_interp >= 0.0 and q_old < 0.0):
                        phase_int += pi / 2.0

                    if coherent:
                        # AT L651: coherent contribution
                        phase_total = omega * tau_interp.real - phase_int
                        p_real = beam_amp * np.cos(phase_total)
                        p_imag = -beam_amp * np.sin(phase_total)

                        # Apply reflection amplitude (complex multiply)
                        pr = p_real * amp_r - p_imag * amp_i
                        pi_val = p_real * amp_i + p_imag * amp_r

                        # AT ScalePressure uses -1/sqrt(r) for point sources and
                        # 4*sqrt(pi) for line sources.
                        if line_source:
                            cyl = 4.0 * np.sqrt(pi)
                        elif r_rcv > 1.0:
                            cyl = -1.0 / np.sqrt(r_rcv)
                        else:
                            cyl = -1.0

                        field_real[ir_g, iz_g] += pr * cyl
                        field_imag[ir_g, iz_g] += pi_val * cyl
                    else:
                        amp_abs_sq = amp_r * amp_r + amp_i * amp_i
                        amp_abs_sq *= source_factor * source_factor
                        amp_abs_sq *= np.exp(2.0 * omega * tau_interp.imag)
                        field_incoh[ir_g, iz_g] += np.sqrt(2.0 * pi) * const * const * amp_abs_sq * W

            range_cursor = r2

    return field_real, field_imag, field_incoh


@njit(fastmath=True)
def gaussian_fields_to_tl(
    r_grid: np.ndarray,
    field_real: np.ndarray,
    field_imag: np.ndarray,
    field_incoh: np.ndarray,
    coherent: bool,
    line_source: bool = False,
) -> np.ndarray:
    n_r, n_z = field_real.shape
    TL = np.zeros((n_r, n_z))
    for ir in range(n_r):
        for iz in range(n_z):
            if coherent:
                intensity = field_real[ir, iz] ** 2 + field_imag[ir, iz] ** 2
            else:
                r_rcv = abs(r_grid[ir])
                if line_source:
                    line_scale = 4.0 * np.sqrt(np.pi)
                    intensity = field_incoh[ir, iz] * line_scale * line_scale
                elif r_rcv > 1.0:
                    intensity = field_incoh[ir, iz] / r_rcv
                else:
                    intensity = 0.0
            if intensity < 1e-30:
                TL[ir, iz] = 120.0
            else:
                TL[ir, iz] = -10.0 * np.log10(intensity)

    return TL


@njit(fastmath=True)
def intensity_field_to_tl(
    r_grid: np.ndarray,
    field_incoh: np.ndarray,
    line_source: bool = False,
) -> np.ndarray:
    n_r, n_z = field_incoh.shape
    TL = np.zeros((n_r, n_z))
    for ir in range(n_r):
        r_rcv = abs(r_grid[ir])
        for iz in range(n_z):
            if line_source:
                line_scale = 4.0 * np.sqrt(np.pi)
                intensity = field_incoh[ir, iz] * line_scale * line_scale
            elif r_rcv > 1.0:
                intensity = field_incoh[ir, iz] / r_rcv
            else:
                intensity = 0.0
            if intensity < 1e-30:
                TL[ir, iz] = 120.0
            else:
                TL[ir, iz] = -10.0 * np.log10(intensity)
    return TL


@njit(fastmath=True)
def scale_intensity_field(r_grid, field_incoh, line_source=False):
    """Return scaled linear squared-field values without any display floor."""
    intensity = np.zeros_like(field_incoh)
    for ir in range(len(r_grid)):
        for iz in range(field_incoh.shape[1]):
            if line_source:
                scale = 4.0*np.sqrt(np.pi)
                intensity[ir, iz] = field_incoh[ir, iz]*scale*scale
            elif abs(r_grid[ir]) > 1.0:
                intensity[ir, iz] = field_incoh[ir, iz]/abs(r_grid[ir])
    return intensity


def power_to_tl(intensity):
    """Apply the existing 120 dB zero display only after complete summation."""
    if np.iscomplexobj(intensity):
        raise ValueError("Bellhop intensity must be real squared-field values")
    values = np.asarray(intensity, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise FloatingPointError("Bellhop intensity must be finite and nonnegative")
    tl = -10.*np.log10(np.maximum(values, 1e-30))
    tl[values < 1e-30] = 120.
    return tl
