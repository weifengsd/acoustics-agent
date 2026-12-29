import numpy as np

from .core import pekeris_root
from pyacoustics.solvers.source_pattern import source_beam_pattern_amplitudes


NATIVE_GREEN_PHASE = np.exp(-.75j*np.pi)


def sample_field_modes(modes, depths, wavenumbers, samples, *, mode_metadata=None, frequency_hz=None,
                       mode_interpolation="linear", sampling_context=None):
    """Sample water modes and acoustic tails without endpoint clamping."""
    if mode_interpolation not in {"linear","ode-cubic"}:
        raise ValueError("Mode interpolation must be linear or ode-cubic")
    if mode_interpolation=="ode-cubic":
        from .modal_sampling import ClosedModeSampling
        if not isinstance(sampling_context,ClosedModeSampling):
            raise ValueError("ODE cubic interpolation requires closed-fluid spatial sampling context")
        return sampling_context.sample(modes,depths,samples,frequency_hz)
    if sampling_context is not None:
        raise ValueError("Linear interpolation does not consume a sampling context")
    samples = np.asarray(samples, dtype=float)
    depths = np.asarray(depths, dtype=float)
    values = np.asarray([np.interp(samples, depths, row) for row in modes], dtype=complex).reshape(len(modes), len(samples))
    outside = (samples < depths[0]) | (samples > depths[-1])
    if not np.any(outside):
        return values
    if mode_metadata is None:
        raise ValueError("Kraken halfspace samples require mode_metadata")
    frequency = frequency_hz if frequency_hz is not None else mode_metadata.get("frequency")
    if frequency is None or not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Kraken halfspace samples require a finite positive frequency")
    family = mode_metadata.get("model_family", "KRAKENC" if np.iscomplexobj(modes) else "KRAKEN")
    if family not in {"KRAKEN", "KRAKENC"}:
        raise ValueError("Kraken modal family must be KRAKEN or KRAKENC")
    waves = np.asarray(wavenumbers) if family == "KRAKENC" else np.real(wavenumbers)
    omega = 2*np.pi*frequency
    for side, mask, index in [("top", samples < depths[0], 0), ("bottom", samples > depths[-1], -1)]:
        if not np.any(mask):
            continue
        boundary = mode_metadata.get(side, {})
        if boundary.get("bc") != "A" or abs(complex(boundary.get("c_s", 0.))) != 0:
            raise NotImplementedError("Kraken samples outside the water column require an acoustic halfspace; elastic components need a separate model")
        c_p = complex(boundary.get("c_p", 0.))
        if not np.isfinite(c_p) or c_p == 0:
            raise ValueError("Kraken halfspace c_p must be finite and nonzero")
        gamma = np.asarray([pekeris_root(k*k-(omega/c_p)**2) for k in waves])
        with np.errstate(over="ignore", invalid="ignore"):
            tail = modes[:, index, None]*np.exp(-gamma[:, None]*abs(samples[mask]-depths[index]))
        if not np.isfinite(tail).all():
            raise RuntimeError("Kraken halfspace modal tail overflow; check spectral coverage and sample depths")
        values[:, mask] = tail
    return values


def align_adiabatic_mode_phases(profile_modes, profile_depths, *, bilinear_normalized=False):
    """Make independently solved adiabatic modes phase-continuous in range.

    Eigenvectors have an arbitrary complex phase.  AT's sequential profile
    solver carries a consistent choice into Field, whereas independent native
    solves may flip an individual mode between adjacent profiles.  Aligning
    each profile to the previous one on their common depth interval prevents
    those arbitrary flips from becoming false physical cancellations during
    mode-shape interpolation.
    """

    modes_by_profile = tuple(np.asarray(modes, dtype=np.complex128).copy() for modes in profile_modes)
    depths_by_profile = tuple(np.asarray(depths, dtype=np.float64) for depths in profile_depths)
    if len(modes_by_profile) != len(depths_by_profile) or not modes_by_profile:
        raise ValueError("profile_modes and profile_depths must be equally sized non-empty sequences")
    mode_count = modes_by_profile[0].shape[0]
    if mode_count == 0:
        return modes_by_profile, np.empty((len(modes_by_profile), 0), dtype=np.complex128)
    for modes, depths in zip(modes_by_profile, depths_by_profile):
        if modes.ndim != 2 or modes.shape[0] != mode_count or modes.shape[1] != depths.size:
            raise ValueError("each adiabatic mode array must match its depth grid and mode count")
        if depths.size < 2 or np.any(np.diff(depths) <= 0.0):
            raise ValueError("adiabatic profile depth grids must be strictly increasing with at least two values")

    phase_factors = np.ones((len(modes_by_profile), mode_count), dtype=np.complex128)
    for profile_index in range(1, len(modes_by_profile)):
        previous_depths = depths_by_profile[profile_index - 1]
        current_depths = depths_by_profile[profile_index]
        lower = max(float(previous_depths[0]), float(current_depths[0]))
        upper = min(float(previous_depths[-1]), float(current_depths[-1]))
        if upper <= lower:
            raise ValueError("adjacent adiabatic profiles require an overlapping depth interval")
        comparison_depths = np.unique(
            np.concatenate(
                (
                    previous_depths[(previous_depths >= lower) & (previous_depths <= upper)],
                    current_depths[(current_depths >= lower) & (current_depths <= upper)],
                )
            )
        )
        if comparison_depths.size < 2:
            comparison_depths = np.array([lower, upper], dtype=np.float64)
        for mode_index in range(mode_count):
            previous = np.interp(comparison_depths, previous_depths, modes_by_profile[profile_index - 1][mode_index])
            current = np.interp(comparison_depths, current_depths, modes_by_profile[profile_index][mode_index])
            overlap = np.vdot(previous, current)
            if abs(overlap) > 1.0e-20:
                factor = (-1. if overlap.real < 0 else 1.) if bilinear_normalized else np.conj(overlap) / abs(overlap)
                modes_by_profile[profile_index][mode_index] *= factor
                phase_factors[profile_index, mode_index] = factor
    return modes_by_profile, phase_factors


def compute_field(
    modes: np.ndarray, roots: np.ndarray, 
    z_arr: np.ndarray, r_arr: np.ndarray, 
    z_s: float, z_r_arr: np.ndarray, 
    rho_s: float = 1.0,
    field_option: str = "RA",
    receiver_range_offsets_m: np.ndarray | None = None,
    source_beam_pattern=None,
    frequency_hz: float | None = None,
    source_sound_speed_mps: float | None = None,
    return_pressure: bool = False,
    phase_convention: str = "native",
    mode_metadata=None,
    radial_transform: str = "asymptotic",
    return_intensity: bool = False,
    mode_interpolation: str = "linear",
    sampling_context=None,
) -> np.ndarray:
    """
    Computes the Transmission Loss (TL) field using modal expansion.
    
    modes: shape (M, N) where N is len(z_arr)
    roots: shape (M,) eigenvalues k^2
    z_arr: shape (N,) depth grid
    r_arr: shape (R,) range grid
    z_s: source depth
    z_r_arr: shape (Z,) receiver depth grid
    rho_s: density at source depth
    field_option: AT Field option string. Character 1 controls source/range
        normalization (``R``/``X``/``S``), character 3 controls source beam
        pattern use, and character 4 controls coherent/incoherent addition.
    receiver_range_offsets_m: optional range offset per receiver depth for
        AT Field array tilt semantics.
    radial_transform: ``asymptotic`` retains AT Field behavior. ``hankel``
        uses -i*pi*H0^(1)(k*r) for an RI cylindrical point source, including
        any evanescent poles supplied by the caller. This does not add poles
        or a continuum to the input modal table. Positive effective ranges
        and the native phasor are required; singular cutoffs are rejected.
    
    Returns: TL (Z, R), complex pressure, or unfloored squared unit-source
        response when return_intensity=True. Pressure/intensity requests are exclusive.
    """
    if not isinstance(return_intensity, (bool, np.bool_)):
        raise TypeError("return_intensity must be a boolean")
    if return_intensity and return_pressure:
        raise ValueError("Choose pressure or intensity, not both")
    if radial_transform not in {"asymptotic", "hankel"}:
        raise ValueError("Kraken radial_transform must be asymptotic or hankel")
    if mode_interpolation not in {"linear","ode-cubic"}:
        raise ValueError("Mode interpolation must be linear or ode-cubic")
    if radial_transform == "hankel":
        option = (field_option or "RA").strip().strip("'\"").upper().ljust(4)
        if option[0] != "R" or option[1] not in {" ", "A"}:
            raise ValueError("Exact Hankel synthesis requires an RI cylindrical point source (R/RA)")
        if phase_convention != "native":
            raise ValueError("Exact Hankel synthesis requires the native exp(-i omega t) phasor")
    M, N = modes.shape
    R = len(r_arr)
    Z = len(z_r_arr)
    
    if M == 0:
        if return_intensity:
            return np.zeros((Z, R), dtype=np.float64)
        if return_pressure:
            return np.zeros((Z, R), dtype=np.complex128)
        return np.full((Z, R), 100.0) # High TL if no modes
        
    k_m = np.sqrt(roots.astype(np.complex128))
    
    phi_s = sample_field_modes(modes, z_arr, k_m, np.array([z_s]), mode_metadata=mode_metadata,
                               frequency_hz=frequency_hz,mode_interpolation=mode_interpolation,sampling_context=sampling_context)[:, 0]
    phi_r = sample_field_modes(modes, z_arr, k_m, z_r_arr, mode_metadata=mode_metadata,
                               frequency_hz=frequency_hz,mode_interpolation=mode_interpolation,sampling_context=sampling_context)
        
    option = (field_option or "RA").strip().strip("'\"").upper().ljust(4)
    option0 = option[0]
    if option0 not in {"R", "X", "S"}:
        raise ValueError("Kraken field_option must start with 'R', 'X', or 'S'")
    if option[2] not in {" ", "O"}:
        if option[2] != "*":
            raise ValueError("Kraken field_option character 3 must be blank, 'O', or '*'")
    if option[2] == "*" and source_beam_pattern is None:
        raise ValueError("Kraken Field source beam pattern option requires SourceModel.beam_pattern")
    if source_beam_pattern is not None and option[2] != "*":
        raise ValueError("Kraken Field source beam patterns require field_option character 3 '*' ")
    if option[3] not in {" ", "C", "I"}:
        raise ValueError("Kraken field_option character 4 must be blank, 'C', or 'I'")
    incoherent = option[3] == "I"
    if return_pressure and incoherent:
        raise ValueError("Incoherent modal intensity has no complex pressure")

    if source_beam_pattern is not None:
        if z_s < z_arr[0] or z_s > z_arr[-1]:
            raise NotImplementedError("Kraken source beam patterns in halfspaces require separate angle validation")
        if frequency_hz is None or source_sound_speed_mps is None:
            raise ValueError("Kraken Field source beam patterns require frequency_hz and source_sound_speed_mps")
        omega = 2.0 * np.pi * float(frequency_hz)
        real_k = np.maximum(np.real(k_m), 1.0e-12)
        vertical_k = np.sqrt(np.maximum((omega / float(source_sound_speed_mps)) ** 2 - real_k ** 2, 0.0))
        grazing_angles = np.degrees(np.arctan2(vertical_k, real_k))
        phi_s *= source_beam_pattern_amplitudes(source_beam_pattern, grazing_angles)

    if phase_convention not in {"native", "legacy-native"}:
        raise ValueError("phase_convention must be native or legacy-native")
    const_factor = np.sqrt(2.0 * np.pi)
    if phase_convention == "native":
        # Conjugate AT's i*exp(i*pi/4) with outgoing exp(+i*k*r).
        const_factor *= NATIVE_GREEN_PHASE
    
    pressure = np.zeros((Z, R), dtype=np.complex128)
    intensity = np.zeros((Z, R), dtype=np.float64) if incoherent else None

    if receiver_range_offsets_m is None:
        range_offsets = np.zeros(Z, dtype=np.float64)
    else:
        range_offsets = np.asarray(receiver_range_offsets_m, dtype=np.float64)
        if range_offsets.size == 1:
            range_offsets = np.full(Z, float(range_offsets[0]), dtype=np.float64)
        elif range_offsets.size != Z:
            raise ValueError("receiver_range_offsets_m must have length 1 or match receiver depths")

    if radial_transform == "hankel":
        from scipy.special import hankel1
        effective_ranges = r_arr.reshape(1, -1) + range_offsets.reshape(-1, 1)
        if not np.isfinite(effective_ranges).all() or np.any(effective_ranges <= 0):
            raise ValueError("Exact Hankel synthesis requires finite positive effective ranges; r=0 is singular")
        if not np.isfinite(k_m).all() or np.any(k_m == 0):
            raise ValueError("Exact Hankel synthesis requires finite nonzero wavenumbers; a cutoff pole is singular")
        # H0^(1)(kr) ~ sqrt(2/(pi*kr))*exp(i*(kr-pi/4)).
        # -i*pi matches the unchanged AT-conjugated large-range reference.
        for m in range(M):
            contribution = (-1j * np.pi) * phi_s[m] * phi_r[m, :, None] * hankel1(0, k_m[m]*effective_ranges)
            if incoherent:
                intensity += np.abs(contribution)**2
            else:
                pressure += contribution
        if incoherent:
            pressure = np.sqrt(intensity).astype(np.complex128)
        if not np.isfinite(pressure).all():
            raise FloatingPointError("Exact Hankel modal sum is nonfinite; check roots, ranges and material gain")
        if return_intensity:
            return abs(pressure)**2
        if return_pressure:
            return pressure
        return -20. * np.log10(np.maximum(abs(pressure), 1e-20))
    
    # Mode sum
    for m in range(M):
        # shape (1, R)
        if option0 == "X":
            modal_norm = k_m[m]
        else:
            modal_norm = np.sqrt(k_m[m])
        range_phase = np.exp(1j * k_m[m] * (r_arr.reshape(1, -1) + range_offsets.reshape(-1, 1))) / modal_norm
        # shape (Z, 1)
        depth_amp = (phi_s[m] * phi_r[m, :]).reshape(-1, 1)
        
        # Outer product sum
        contribution = depth_amp * range_phase
        if incoherent:
            intensity += np.abs(contribution) ** 2
        else:
            pressure += contribution

    if incoherent:
        pressure = np.sqrt(intensity).astype(np.complex128)
        
    # Apply constants and spreading
    if option0 == "R":
        r_eff = r_arr.reshape(1, -1) + range_offsets.reshape(-1, 1)
        r_safe = np.where(np.abs(r_eff) <= 1.0e-10, 1.0e-10, np.abs(r_eff))
        pressure *= const_factor / np.sqrt(r_safe)
    else:
        pressure *= const_factor
    
    if return_intensity:
        return abs(pressure)**2
    if return_pressure:
        return pressure

    # Calculate TL
    # If pressure is 0, clip to a small number to avoid log10(0)
    p_abs = np.abs(pressure)
    p_abs = np.where(p_abs < 1e-20, 1e-20, p_abs)
    
    TL = -20.0 * np.log10(p_abs)
    
    return TL


def compute_adiabatic_field(
    profile_wavenumbers: np.ndarray,
    source_modes: np.ndarray,
    receiver_modes: np.ndarray,
    profile_ranges_m: np.ndarray,
    receiver_ranges_m: np.ndarray,
    *,
    field_option: str = "RA",
    return_pressure: bool = False,
) -> np.ndarray:
    """Synthesize a range-dependent Field result with adiabatic modes.

    ``profile_wavenumbers`` is shaped ``(profiles, modes)``.  The source
    mode values belong to the first profile, while ``receiver_modes`` holds
    the mode values sampled at every receiver depth for each profile with
    shape ``(profiles, modes, receiver_depths)``.  Between adjacent profile
    ranges the modal wavenumber and receiver mode shape are linearly
    interpolated; modal phase is accumulated by midpoint quadrature.  This
    is the AT Field adiabatic contract, expressed using the native Kraken
    phasor convention used by :func:`compute_field`.
    """

    wavenumbers = np.asarray(profile_wavenumbers, dtype=np.complex128)
    phi_source = np.asarray(source_modes, dtype=np.complex128)
    phi_receiver = np.asarray(receiver_modes, dtype=np.complex128)
    profile_ranges = np.asarray(profile_ranges_m, dtype=np.float64)
    ranges = np.asarray(receiver_ranges_m, dtype=np.float64)

    if wavenumbers.ndim != 2 or wavenumbers.shape[0] < 2:
        raise ValueError("Adiabatic Field requires at least two profile mode sets")
    n_profiles, mode_count = wavenumbers.shape
    if phi_source.shape != (mode_count,):
        raise ValueError("source_modes must contain one value per adiabatic mode")
    if phi_receiver.ndim != 3 or phi_receiver.shape[:2] != (n_profiles, mode_count):
        raise ValueError("receiver_modes must have shape (profiles, modes, receiver_depths)")
    if profile_ranges.shape != (n_profiles,):
        raise ValueError("profile_ranges_m must contain one range per profile")
    if not np.isfinite(profile_ranges).all() or profile_ranges[0] != 0.0:
        raise ValueError("Adiabatic Field profile ranges must begin at 0 m")
    if np.any(np.diff(profile_ranges) <= 0.0):
        raise ValueError("Adiabatic Field profile ranges must be strictly increasing")
    if ranges.ndim != 1 or np.any(np.diff(ranges) < 0.0) or np.any(ranges < 0.0):
        raise ValueError("Adiabatic Field receiver ranges must be sorted non-negative values")

    option = (field_option or "RA").strip().strip("'\"").upper().ljust(4)
    if option[0] not in {"R", "X", "S"}:
        raise ValueError("Kraken field_option must start with 'R', 'X', or 'S'")
    if option[1] != "A":
        raise ValueError("Adiabatic Field synthesis requires field_option character 2 'A'")
    if option[3] not in {" ", "C", "I"}:
        raise ValueError("Kraken field_option character 4 must be blank, 'C', or 'I'")
    incoherent = option[3] == "I"
    if return_pressure and incoherent:
        raise ValueError("Incoherent modal intensity has no complex pressure")

    depth_count = phi_receiver.shape[2]
    pressure = np.zeros((depth_count, ranges.size), dtype=np.complex128)
    intensity = np.zeros((depth_count, ranges.size), dtype=np.float64) if incoherent else None
    phase_integral = np.zeros(mode_count, dtype=np.complex128)
    segment_index = 0
    previous_range = 0.0
    sqrt_two_pi = np.sqrt(2.0 * np.pi)*NATIVE_GREEN_PHASE

    for range_index, receiver_range in enumerate(ranges):
        while segment_index < n_profiles - 1 and receiver_range > profile_ranges[segment_index + 1]:
            boundary = profile_ranges[segment_index + 1]
            midpoint = 0.5 * (previous_range + boundary)
            fraction = (midpoint - profile_ranges[segment_index]) / (
                profile_ranges[segment_index + 1] - profile_ranges[segment_index]
            )
            k_mid = wavenumbers[segment_index] + fraction * (
                wavenumbers[segment_index + 1] - wavenumbers[segment_index]
            )
            phase_integral += k_mid * (boundary - previous_range)
            previous_range = boundary
            segment_index += 1

        if segment_index < n_profiles - 1:
            right_index = segment_index + 1
            segment_width = profile_ranges[right_index] - profile_ranges[segment_index]
            fraction = (receiver_range - profile_ranges[segment_index]) / segment_width
            midpoint = 0.5 * (previous_range + receiver_range)
            midpoint_fraction = (midpoint - profile_ranges[segment_index]) / segment_width
        else:
            right_index = segment_index
            fraction = 0.0
            midpoint_fraction = 0.0

        k_left = wavenumbers[segment_index]
        k_right = wavenumbers[right_index]
        k_current = k_left + fraction * (k_right - k_left)
        k_mid = k_left + midpoint_fraction * (k_right - k_left)
        phase_integral += k_mid * (receiver_range - previous_range)
        previous_range = receiver_range

        modal = sqrt_two_pi * phi_source * np.exp(1j * phase_integral)
        if option[0] == "R":
            if receiver_range == 0.0:
                modal[:] = 0.0
            else:
                modal /= np.sqrt(k_current * receiver_range)
        elif option[0] == "X":
            modal /= k_current
        else:
            modal /= np.sqrt(k_current)

        phi_current = phi_receiver[segment_index] + fraction * (
            phi_receiver[right_index] - phi_receiver[segment_index]
        )
        contribution = phi_current * modal[:, np.newaxis]
        if incoherent:
            intensity[:, range_index] = np.sum(np.abs(contribution) ** 2, axis=0)
        else:
            pressure[:, range_index] = np.sum(contribution, axis=0)

    if incoherent:
        pressure = np.sqrt(np.maximum(intensity, 0.0)).astype(np.complex128)
    if return_pressure:
        return pressure
    magnitude = np.maximum(np.abs(pressure), 1.0e-20)
    return -20.0 * np.log10(magnitude)


def compute_coupled_field(
    profile_wavenumbers,
    profile_modes,
    profile_depths,
    profile_densities,
    source_modes: np.ndarray,
    profile_ranges_m: np.ndarray,
    receiver_ranges_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    *,
    field_option: str = "RC",
    profile_boundaries=None,
    angular_frequency_rad_s: float | None = None,
    return_pressure: bool = False,
) -> np.ndarray:
    """Synthesize a range-dependent Field result with coupled modes.

    Adjacent profile ranges define profile locations rather than physical
    discontinuities.  Each coupling interface lies at their midpoint: modal
    amplitudes propagate to that interface in the left profile, the full
    pressure is projected onto every mode of the right profile with the
    density-weighted inner product, and the result then propagates onward.
    This permits energy initially limited by ``source_modes`` to excite the
    complete mode set of later profiles.  When ``profile_boundaries`` is
    supplied, modal pressure and mode shapes are continued through acoustic
    halfspaces outside their tabulated water columns, matching AT
    ``EvaluateCM`` when adjacent profile depths differ.
    """

    wavenumbers = tuple(np.asarray(values, dtype=np.complex128) for values in profile_wavenumbers)
    modes = tuple(np.asarray(values, dtype=np.complex128) for values in profile_modes)
    depths = tuple(np.asarray(values, dtype=np.float64) for values in profile_depths)
    densities = tuple(np.asarray(values, dtype=np.float64) for values in profile_densities)
    source = np.asarray(source_modes, dtype=np.complex128)
    profile_ranges = np.asarray(profile_ranges_m, dtype=np.float64)
    ranges = np.asarray(receiver_ranges_m, dtype=np.float64)
    receiver_depths = np.asarray(receiver_depths_m, dtype=np.float64)

    profile_count = len(wavenumbers)
    if profile_count < 2 or not (
        len(modes) == len(depths) == len(densities) == profile_count
    ):
        raise ValueError("Coupled Field requires matching mode, depth, density, and wavenumber profile sets")
    if profile_ranges.shape != (profile_count,) or profile_ranges[0] != 0.0:
        raise ValueError("Coupled Field profile ranges must begin at 0 m and match the profiles")
    if not np.isfinite(profile_ranges).all() or np.any(np.diff(profile_ranges) <= 0.0):
        raise ValueError("Coupled Field profile ranges must be strictly increasing")
    if ranges.ndim != 1 or np.any(ranges < 0.0) or np.any(np.diff(ranges) < 0.0):
        raise ValueError("Coupled Field receiver ranges must be sorted non-negative values")
    if receiver_depths.ndim != 1:
        raise ValueError("Coupled Field receiver depths must be one-dimensional")
    for profile_index in range(profile_count):
        if modes[profile_index].ndim != 2 or modes[profile_index].shape != (
            wavenumbers[profile_index].size,
            depths[profile_index].size,
        ):
            raise ValueError("each coupled profile mode array must match its wavenumbers and depth grid")
        if depths[profile_index].size < 2 or np.any(np.diff(depths[profile_index]) <= 0.0):
            raise ValueError("coupled profile depth grids must be strictly increasing with at least two values")
        if densities[profile_index].shape != depths[profile_index].shape or np.any(densities[profile_index] <= 0.0):
            raise ValueError("each coupled profile density grid must be positive and match its depth grid")
    if source.ndim != 1 or source.size > wavenumbers[0].size:
        raise ValueError("source_modes may contain no more modes than the first coupled profile")

    if profile_boundaries is None:
        boundaries = tuple({} for _ in range(profile_count))
    else:
        boundaries = tuple(profile_boundaries)
        if len(boundaries) != profile_count:
            raise ValueError("profile_boundaries must contain one boundary mapping per coupled profile")
        if angular_frequency_rad_s is None or float(angular_frequency_rad_s) <= 0.0:
            raise ValueError("coupled halfspace-tail transfer requires a positive angular_frequency_rad_s")
    omega = None if angular_frequency_rad_s is None else float(angular_frequency_rad_s)

    option = (field_option or "RC").strip().strip("'\"").upper().ljust(4)
    if option[0] not in {"R", "X", "S"} or option[1] != "C":
        raise ValueError("Coupled Field requires an RC, XC, or SC option")
    if option[2] not in {" ", "O", "*"}:
        raise ValueError("Kraken field_option character 3 must be blank, 'O', or '*'")
    if option[3] not in {" ", "C"}:
        raise NotImplementedError("AT Field coupled modes do not support incoherent mode addition")

    interface_ranges = 0.5 * (profile_ranges[:-1] + profile_ranges[1:])
    amplitudes = np.zeros(wavenumbers[0].size, dtype=np.complex128)
    source_count = source.size
    if option[0] == "X":
        amplitudes[:source_count] = np.sqrt(2.0 * np.pi)*NATIVE_GREEN_PHASE * source / wavenumbers[0][:source_count]
    else:
        amplitudes[:source_count] = np.sqrt(2.0 * np.pi)*NATIVE_GREEN_PHASE * source / np.sqrt(wavenumbers[0][:source_count])

    pressure = np.zeros((receiver_depths.size, ranges.size), dtype=np.complex128)
    active_profile = 0
    previous_range = 0.0
    for range_index, receiver_range in enumerate(ranges):
        while active_profile < profile_count - 1 and receiver_range > interface_ranges[active_profile]:
            interface_range = interface_ranges[active_profile]
            amplitudes *= np.exp(1j * wavenumbers[active_profile] * (interface_range - previous_range))

            next_profile = active_profile + 1
            next_depths = depths[next_profile]
            integration_depths = np.unique(
                np.concatenate((depths[active_profile], next_depths))
            )
            old_mode_values = _sample_coupled_modes(
                modes[active_profile],
                depths[active_profile],
                wavenumbers[active_profile],
                integration_depths,
                boundaries[active_profile],
                omega,
            )
            old_amplitudes = amplitudes.copy()
            pressure_on_interface = old_amplitudes @ old_mode_values
            next_mode_values = _sample_coupled_modes(
                modes[next_profile],
                next_depths,
                wavenumbers[next_profile],
                integration_depths,
                boundaries[next_profile],
                omega,
            )
            next_density = _sample_coupled_density(
                densities[next_profile],
                next_depths,
                integration_depths,
                boundaries[next_profile],
            )
            projection_integrand = next_mode_values * (pressure_on_interface / next_density)[np.newaxis, :]
            amplitudes = np.sum(
                0.5 * (projection_integrand[:, 1:] + projection_integrand[:, :-1])
                * np.diff(integration_depths)[np.newaxis, :],
                axis=1,
            )
            amplitudes += _coupled_halfspace_projection_tail(
                amplitudes_before_projection=old_amplitudes,
                old_modes=old_mode_values,
                old_wavenumbers=wavenumbers[active_profile],
                old_boundary=boundaries[active_profile],
                new_modes=next_mode_values,
                new_wavenumbers=wavenumbers[next_profile],
                new_boundary=boundaries[next_profile],
                new_density=next_density,
                integration_depths=integration_depths,
                omega=omega,
            )
            active_profile = next_profile
            previous_range = interface_range

        amplitudes *= np.exp(1j * wavenumbers[active_profile] * (receiver_range - previous_range))
        previous_range = receiver_range
        receiver_modes = _sample_coupled_modes(
            modes[active_profile],
            depths[active_profile],
            wavenumbers[active_profile],
            receiver_depths,
            boundaries[active_profile],
            omega,
        )
        pressure[:, range_index] = amplitudes @ receiver_modes
        if option[0] == "R" and receiver_range != 0.0:
            pressure[:, range_index] /= np.sqrt(receiver_range)

    magnitude = np.maximum(np.abs(pressure), 1.0e-20)
    if return_pressure:
        return pressure
    return -20.0 * np.log10(magnitude)


def _sample_coupled_modes(modes, depths, wavenumbers, sample_depths, boundary, omega):
    """Sample modes in their water column and AT-style acoustic tails."""

    samples = np.asarray(sample_depths, dtype=np.float64)
    values = np.asarray(
        [np.interp(samples, depths, mode) for mode in modes],
        dtype=np.complex128,
    )
    top_mask = samples < depths[0]
    bottom_mask = samples > depths[-1]
    if np.any(top_mask):
        values[:, top_mask] = _coupled_halfspace_tail(
            modes[:, 0],
            wavenumbers,
            samples[top_mask],
            float(depths[0]),
            boundary.get("top", {}),
            omega,
        )
    if np.any(bottom_mask):
        values[:, bottom_mask] = _coupled_halfspace_tail(
            modes[:, -1],
            wavenumbers,
            samples[bottom_mask],
            float(depths[-1]),
            boundary.get("bottom", {}),
            omega,
        )
    return values


def _coupled_halfspace_tail(endpoint_modes, wavenumbers, sample_depths, boundary_depth, boundary, omega):
    """Return decaying acoustic halfspace mode tails, or zero for hard bounds."""

    if omega is None or str(boundary.get("bc", "")).upper() != "A":
        return np.zeros((len(wavenumbers), len(sample_depths)), dtype=np.complex128)
    c_p = complex(boundary.get("c_p", 0.0))
    if abs(c_p) <= 1.0e-12:
        return np.zeros((len(wavenumbers), len(sample_depths)), dtype=np.complex128)
    gamma = np.asarray([pekeris_root(k**2 - (omega / c_p) ** 2) for k in wavenumbers])
    distance = np.abs(np.asarray(sample_depths, dtype=np.float64) - boundary_depth)
    return endpoint_modes[:, np.newaxis] * np.exp(-gamma[:, np.newaxis] * distance[np.newaxis, :])


def _coupled_halfspace_projection_tail(
    *,
    amplitudes_before_projection,
    old_modes,
    old_wavenumbers,
    old_boundary,
    new_modes,
    new_wavenumbers,
    new_boundary,
    new_density,
    integration_depths,
    omega,
):
    """Return AT EvaluateCM's analytic top/bottom halfspace projections."""

    if omega is None:
        return np.zeros(new_wavenumbers.size, dtype=np.complex128)

    contribution = np.zeros(new_wavenumbers.size, dtype=np.complex128)
    for old_index, new_index, side in ((0, 0, "top"), (-1, -1, "bottom")):
        new_halfspace = new_boundary.get(side, {})
        if str(new_halfspace.get("bc", "")).upper() != "A":
            continue
        new_c_p = complex(new_halfspace.get("c_p", 0.0))
        if abs(new_c_p) <= 1.0e-12:
            continue

        old_halfspace = old_boundary.get(side, {})
        if str(old_halfspace.get("bc", "")).upper() == "A":
            old_c_p = complex(old_halfspace.get("c_p", 0.0))
            if abs(old_c_p) > 1.0e-12:
                old_gamma = np.asarray(
                    [pekeris_root(k**2 - (omega / old_c_p) ** 2) for k in old_wavenumbers]
                )
            else:
                old_gamma = np.zeros(old_wavenumbers.size, dtype=np.complex128)
        else:
            old_gamma = np.zeros(old_wavenumbers.size, dtype=np.complex128)
        new_gamma = np.asarray(
            [pekeris_root(k**2 - (omega / new_c_p) ** 2) for k in new_wavenumbers]
        )

        old_depth = float(old_halfspace.get("depth", integration_depths[old_index]))
        new_depth = float(new_halfspace.get("depth", integration_depths[new_index]))
        old_endpoint = old_modes[:, old_index] * np.exp(-old_gamma * (new_depth - old_depth))
        new_endpoint = new_modes[:, new_index]
        rho_new = float(new_halfspace.get("rho", new_density[new_index]) or new_density[new_index])
        if rho_new <= 0.0:
            continue
        denominator = old_gamma[np.newaxis, :] + new_gamma[:, np.newaxis]
        valid = np.abs(denominator) > 1.0e-14
        kernel = np.zeros_like(denominator, dtype=np.complex128)
        kernel[valid] = 1.0 / denominator[valid]
        contribution += new_endpoint / rho_new * (kernel @ (amplitudes_before_projection * old_endpoint))
    return contribution


def _sample_coupled_density(densities, depths, sample_depths, boundary):
    """Evaluate density on the projection grid, including acoustic tails."""

    samples = np.asarray(sample_depths, dtype=np.float64)
    values = np.interp(samples, depths, densities).astype(np.float64)
    for mask, side, fallback in (
        (samples < depths[0], "top", densities[0]),
        (samples > depths[-1], "bottom", densities[-1]),
    ):
        if np.any(mask):
            tail_density = float(boundary.get(side, {}).get("rho", fallback) or fallback)
            values[mask] = tail_density
    return values
