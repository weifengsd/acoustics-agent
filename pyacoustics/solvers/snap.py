"""SNAP environment parsing and explicit physical-parameter state."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import numpy.typing as npt
from scipy.special import hankel2, roots_legendre

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.options import LegacyOptions
from .legacy.parameters import ParameterSpace
from .base import ForwardModelRejected


@dataclass(frozen=True)
class SnapOptions:
    source: str
    incoherent_modes: bool = False
    tilted_array: bool = False
    range_offsets: bool = False
    time_offsets: bool = False
    out_of_plane: bool = False
    coordinate_mode: int = 0
    multiple_sources: bool = False
    multiple_source_spectrum: bool = False
    multiple_beams: bool = False
    multistatic: bool = False
    fixed_bathymetry_modes: bool = False
    pressure_scaling: bool = False
    grain_size: bool = False


def parse_snap_options(text: str) -> SnapOptions:
    """Decode the model-local option line handled by ``snapoption``."""

    source = text.split("!", 1)[0].strip()
    coordinate_mode = 0
    if "x3" in source:
        coordinate_mode = 3
    elif "x2" in source:
        coordinate_mode = 2
    elif "x" in source:
        coordinate_mode = 1
    return SnapOptions(
        source=source,
        incoherent_modes="i" in source,
        tilted_array="t" in source,
        range_offsets="d" in source,
        time_offsets="D" in source,
        out_of_plane="o" in source or "x" in source,
        coordinate_mode=coordinate_mode,
        multiple_sources="m" in source or "M" in source,
        multiple_source_spectrum="M" in source,
        multiple_beams="b" in source,
        multistatic="T" in source,
        fixed_bathymetry_modes="h" in source,
        pressure_scaling="s" in source,
        grain_size="p" in source,
    )


@dataclass
class SnapEnvironment:
    options: SnapOptions
    frequencies: npt.NDArray[np.float64]
    maximum_modes: int
    water_depth: float
    roughness: npt.NDArray[np.float64]
    attenuation: npt.NDArray[np.float64]
    water_heights: npt.NDArray[np.float64]
    water_speeds: npt.NDArray[np.float64]
    sediment_thickness: float
    sediment_density: float
    sediment_heights: npt.NDArray[np.float64]
    sediment_speeds: npt.NDArray[np.float64]
    bottom_density: float
    bottom_compressional_speed: float
    bottom_shear_speed: float
    source_depths: npt.NDArray[np.float64]
    receiver_depths: npt.NDArray[np.float64]
    receiver_ranges: npt.NDArray[np.float64]
    array_tilt: float
    receiver_range_offsets: npt.NDArray[np.float64]
    receiver_time_offsets: npt.NDArray[np.float64]
    array_x: npt.NDArray[np.float64]
    array_y: npt.NDArray[np.float64]
    array_shape: npt.NDArray[np.float64]
    multiple_geometry: npt.NDArray[np.float64]
    grain_size: float | None
    source_factors: npt.NDArray[np.float64]
    source_spectrum: npt.NDArray[np.complex128]
    time_delay: float
    error_variance: float | None
    eof_coefficients: npt.NDArray[np.float64]
    eof_basis: EofBasis | None = None
    # Optional sampled density profile for the finite sediment section.
    # Omitted by legacy SNAP inputs, which retain ``sediment_density``.
    sediment_profile_densities: npt.NDArray[np.float64] | None = None
    sediment_profile_attenuations: npt.NDArray[np.float64] | None = None
    # Rows are the 1-based candidates selected by historical physical 20.
    # Native YAML provides this matrix directly; legacy inputs load it from
    # their optional ``soundspeed.obs`` companion file.
    observed_sound_speed_profiles: npt.NDArray[np.float64] | None = None
    implicit_water_absorption: bool = True

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "SnapEnvironment":
        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("SNAP EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        return updated

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "SnapEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, value in zip(space.parameters, values):
            if spec.physical_index == 11:
                index = spec.layer_index - 1
                if not 0 <= index < updated.eof_coefficients.size:
                    raise IndexError("SNAP EOF coefficient is outside the model")
                updated.eof_coefficients[index] = float(value)
            else:
                updated._assign_physical(
                    spec.physical_index, spec.layer_index, float(value)
                )
        if updated.eof_basis is not None:
            generated = updated.eof_basis.evaluate(updated.eof_coefficients)
            for target, value in zip(updated.eof_basis.targets, generated):
                updated._assign_physical(
                    target.physical_index,
                    target.layer_index,
                    float(value),
                )
        return updated

    def _assign_physical(
        self, physical: int, layer_index: int, value: float
    ) -> None:
        layer = layer_index - 1
        if physical == 1:
            self.water_depth = value
            self.water_heights[-1] = value
        elif physical == 2:
            self.water_speeds[layer] = value
        elif physical == 3:
            self.sediment_speeds[layer] = value
        elif physical == 4:
            if not 0 <= layer_index < self.attenuation.size:
                raise IndexError("SNAP attenuation index is outside the model")
            self.attenuation[layer_index] = value
        elif physical == 5:
            self.roughness[layer] = value
        elif physical == 6:
            self.sediment_density = value
        elif physical == 8:
            self.source_depths[layer] = value
        elif physical == 9:
            self.receiver_ranges[layer] = value
        elif physical == 12:
            self.bottom_compressional_speed = value
        elif physical == 13:
            self.bottom_shear_speed = value
        elif physical == 14:
            self.bottom_density = value
        elif physical == 15:
            self.receiver_depths += value - self.receiver_depths[0]
        elif physical == 16:
            self.water_heights[layer] = value
        elif physical == 17:
            self.sediment_thickness = value
            if self.sediment_heights.size:
                self.sediment_heights[-1] = value
        elif physical == 18:
            self.sediment_heights[layer] = value
        elif physical == 19:
            self.array_tilt = value
        elif physical == 21:
            self.array_shape[layer] = value
        elif physical == 22:
            self.source_factors[layer] = value
        elif physical == 23:
            self.multiple_geometry[layer] = value
        elif physical == 24:
            self.grain_size = value
        elif physical == 25:
            self.receiver_range_offsets[layer] = value
        elif physical == 26:
            self.receiver_time_offsets[layer] = value
        elif physical == 28:
            self.time_delay = value
        elif physical == 29:
            self.error_variance = value
        elif physical == 20:
            profiles = self.observed_sound_speed_profiles
            if profiles is None:
                raise ValueError(
                    "SNAP sound-speed profile selection requires "
                    "environment.sound_speed_candidates or soundspeed.obs"
                )
            if profiles.ndim != 2 or profiles.shape[1] > self.water_speeds.size:
                raise ValueError("SNAP observed sound-speed profile shape is invalid")
            candidate = int(np.floor(value + 0.5))
            if not 1 <= candidate <= profiles.shape[0]:
                raise IndexError("SNAP sound-speed profile selection is outside candidates")
            self.water_speeds[: profiles.shape[1]] = profiles[candidate - 1]
        else:
            raise ValueError(f"unsupported SNAP physical parameter {physical}")


@dataclass(frozen=True)
class ParsedSnap:
    environment: SnapEnvironment
    next_record: int


def parse_snap_observed_sound_speed_profiles(
    text: str, *, water_point_count: int
) -> npt.NDArray[np.float64]:
    """Parse SNAP's legacy ``soundspeed.obs`` candidate-profile matrix."""

    if water_point_count < 2:
        raise ValueError("SNAP water profile must contain at least two points")
    records = [numeric_fields(line) for line in text.splitlines() if line.strip()]
    if not records or len(records[0]) < 2:
        raise LegacyInputError("SNAP soundspeed.obs needs profile and point counts")
    profile_count, point_count = (int(records[0][0]), int(records[0][1]))
    if profile_count < 1 or point_count < 2 or point_count > water_point_count:
        raise LegacyInputError("SNAP soundspeed.obs dimensions are incompatible")
    values = [value for record in records[1:] for value in record]
    required = profile_count * point_count
    if len(values) != required:
        raise LegacyInputError("SNAP soundspeed.obs data count does not match header")
    profiles = np.asarray(values, dtype=np.float64).reshape(profile_count, point_count)
    if np.any(~np.isfinite(profiles)) or np.any(profiles <= 0.0):
        raise LegacyInputError("SNAP soundspeed.obs must contain positive finite speeds")
    return profiles


@dataclass(frozen=True)
class SnapModes:
    """Legacy real modes or continued complex fluid bound poles.

    ``mode_shapes`` contains pressure eigenfunctions sampled on
    ``water_depths``.
    Physical modes use the bilinear ``integral(phi**2 / density) == 1``
    including the decaying bottom tail, without conjugating the complex phi.
    Legacy/real-axis conventions remain the default for historical and SAGA parity.
    """

    frequency: float
    horizontal_wavenumbers: npt.NDArray[np.float64]
    attenuation: npt.NDArray[np.float64]
    water_depths: npt.NDArray[np.float64]
    mode_shapes: npt.NDArray[np.float64] | npt.NDArray[np.complex128]
    mode_policy: str = "legacy"
    total_mode_count: int | None = None
    matching_residuals: npt.NDArray[np.float64] | None = None
    complex_wavenumbers: npt.NDArray[np.complex128] | None = None
    group_velocities: npt.NDArray[np.float64] | None = None

    @property
    def count(self) -> int:
        return int(self.horizontal_wavenumbers.size)

    def amplitudes(self, depths: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Interpolate every normalized mode at one or more water depths."""

        requested = np.asarray(depths, dtype=np.float64)
        if requested.ndim != 1:
            raise ValueError("SNAP mode depths must be one-dimensional")
        if np.any(requested < 0.0) or np.any(
            requested > self.water_depths[-1] + 1.0e-9
        ):
            raise ValueError("SNAP mode depth lies outside the water column")
        return np.vstack(
            [
                np.interp(requested, self.water_depths, shape)
                for shape in self.mode_shapes
            ]
        )


@dataclass(frozen=True)
class _SnapLayerGrid:
    boundaries: npt.NDArray[np.float64]
    thicknesses: npt.NDArray[np.float64]
    speeds: npt.NDArray[np.float64]
    densities: npt.NDArray[np.float64]
    regions: npt.NDArray[np.int64]
    water_layer_count: int


def _profile_layers(
    heights: npt.ArrayLike,
    speeds: npt.ArrayLike,
    *,
    terminal_depth: float,
    offset: float,
    density: float,
    profile_densities: npt.ArrayLike | None = None,
    region: int,
    maximum_step: float,
) -> tuple[list[float], list[float], list[float], list[int]]:
    profile_depths = np.asarray(heights, dtype=np.float64).copy()
    profile_speeds = np.asarray(speeds, dtype=np.float64)
    density_profile = (
        None
        if profile_densities is None
        else np.asarray(profile_densities, dtype=np.float64)
    )
    if (
        profile_depths.ndim != 1
        or profile_speeds.shape != profile_depths.shape
        or profile_depths.size < 2
    ):
        raise ValueError("SNAP sound-speed profiles require at least two points")
    if density_profile is not None and (
        density_profile.shape != profile_depths.shape
        or np.any(density_profile <= 0.0)
    ):
        raise ValueError("SNAP density profiles must match positive speed profiles")
    profile_depths[-1] = terminal_depth
    # ``snapinit`` accepts repeated depth knots.  Historical field inputs
    # use this for an explicit surface value followed by the first profile
    # value at the same depth (for example ``whale.dat``).  A zero-thickness
    # interval contributes nothing to the transfer matrix, so collapse it
    # before constructing the finite-difference grid.  Keep the last value,
    # which is the value used by the following nonzero interval.
    distinct = np.r_[np.diff(profile_depths) != 0.0, True]
    profile_depths = profile_depths[distinct]
    profile_speeds = profile_speeds[distinct]
    if density_profile is not None:
        density_profile = density_profile[distinct]
    if (
        terminal_depth <= 0.0
        or maximum_step <= 0.0
        or np.any(np.diff(profile_depths) <= 0.0)
        or profile_depths[0] != 0.0
    ):
        raise ValueError("SNAP profile depths must increase from zero")

    boundaries: list[float] = []
    layer_speeds: list[float] = []
    layer_densities: list[float] = []
    layer_regions: list[int] = []
    for index in range(profile_depths.size - 1):
        start = float(profile_depths[index])
        stop = float(profile_depths[index + 1])
        count = max(1, int(np.ceil((stop - start) / maximum_step)))
        edges = np.linspace(start, stop, count + 1)
        midpoint = 0.5 * (edges[:-1] + edges[1:])
        fraction = (midpoint - start) / (stop - start)
        values = profile_speeds[index] + fraction * (
            profile_speeds[index + 1] - profile_speeds[index]
        )
        density_values = (
            np.full(count, density, dtype=np.float64)
            if density_profile is None
            else density_profile[index]
            + fraction * (density_profile[index + 1] - density_profile[index])
        )
        boundaries.extend((offset + edges[1:]).tolist())
        layer_speeds.extend(values.tolist())
        layer_densities.extend(density_values.tolist())
        layer_regions.extend([region] * count)
    return boundaries, layer_speeds, layer_densities, layer_regions


def _snap_layer_grid(
    environment: SnapEnvironment, maximum_step: float
) -> _SnapLayerGrid:
    boundaries = [0.0]
    water_bounds, water_speeds, water_densities, water_regions = (
        _profile_layers(
            environment.water_heights,
            environment.water_speeds,
            terminal_depth=environment.water_depth,
            offset=0.0,
            density=1.0,
            region=0,
            maximum_step=maximum_step,
        )
    )
    boundaries.extend(water_bounds)
    speeds = water_speeds
    densities = water_densities
    regions = water_regions
    water_count = len(speeds)
    if environment.sediment_thickness > 0.0:
        sediment_bounds, sediment_speeds, sediment_densities, sediment_regions = (
            _profile_layers(
                environment.sediment_heights,
                environment.sediment_speeds,
                terminal_depth=environment.sediment_thickness,
                offset=environment.water_depth,
                density=environment.sediment_density,
                profile_densities=environment.sediment_profile_densities,
                region=1,
                maximum_step=maximum_step,
            )
        )
        boundaries.extend(sediment_bounds)
        speeds.extend(sediment_speeds)
        densities.extend(sediment_densities)
        regions.extend(sediment_regions)
    boundary_array = np.asarray(boundaries, dtype=np.float64)
    return _SnapLayerGrid(
        boundaries=boundary_array,
        thicknesses=np.diff(boundary_array),
        speeds=np.asarray(speeds, dtype=np.float64),
        densities=np.asarray(densities, dtype=np.float64),
        regions=np.asarray(regions, dtype=np.int64),
        water_layer_count=water_count,
    )


def _propagate_snap_state(
    pressure: npt.NDArray[np.complex128],
    flux: npt.NDArray[np.complex128],
    horizontal_wavenumber: npt.NDArray[np.float64],
    *,
    omega: float,
    speed: float,
    density: float,
    thickness: float,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    vertical_wavenumber = np.sqrt(
        (omega / speed) ** 2 - horizontal_wavenumber**2 + 0.0j
    )
    argument = vertical_wavenumber * thickness
    cosine = np.cos(argument)
    sine = np.sin(argument)
    sine_over_q = np.empty_like(sine)
    near_zero = np.abs(vertical_wavenumber) < 1.0e-12
    sine_over_q[near_zero] = thickness
    sine_over_q[~near_zero] = (
        sine[~near_zero] / vertical_wavenumber[~near_zero]
    )
    next_pressure = (
        cosine * pressure + density * sine_over_q * flux
    )
    next_flux = (
        -(vertical_wavenumber * sine / density) * pressure
        + cosine * flux
    )
    return next_pressure, next_flux


def _snap_characteristic_and_count(
    horizontal_wavenumber: npt.ArrayLike,
    *,
    omega: float,
    grid: _SnapLayerGrid,
    bottom_speed: float,
    bottom_density: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    wavenumber = np.atleast_1d(
        np.asarray(horizontal_wavenumber, dtype=np.float64)
    )
    pressure = np.zeros(wavenumber.shape, dtype=np.complex128)
    flux = np.ones(wavenumber.shape, dtype=np.complex128)
    oscillations = np.zeros(wavenumber.shape, dtype=np.int64)
    for index, thickness in enumerate(grid.thicknesses):
        speed = float(grid.speeds[index])
        density = float(grid.densities[index])
        h = float(thickness)
        q2 = (omega / speed) ** 2 - wavenumber**2
        next_pressure, next_flux = _propagate_snap_state(
            pressure,
            flux,
            wavenumber,
            omega=omega,
            speed=speed,
            density=density,
            thickness=h,
        )
        prop = q2 > 0.0
        if np.any(prop):
            q = np.sqrt(q2[prop])
            p0 = pressure[prop].real
            f0 = flux[prop].real
            phi0 = np.arctan2(q * p0, density * f0) % np.pi
            phi0 = np.where(np.abs(p0) < 1.0e-300, 0.0, phi0)
            oscillations[prop] += np.floor((phi0 + q * h) / np.pi).astype(
                np.int64
            )
        evan = ~prop
        if np.any(evan):
            p0 = pressure[evan].real
            p1 = next_pressure[evan].real
            crossed = (p0 * p1 < 0.0) | ((p0 != 0.0) & (p1 == 0.0))
            oscillations[evan] += crossed.astype(np.int64)
        pressure, flux = next_pressure, next_flux
        # Rescale at every layer so high-frequency evanescent layers never
        # overflow float64 while preserving Sturm-Liouville signs.
        scale = np.maximum(np.maximum(np.abs(pressure), np.abs(flux)), 1.0)
        pressure /= scale
        flux /= scale
    decay = np.sqrt(
        np.maximum(wavenumber**2 - (omega / bottom_speed) ** 2, 0.0)
    )
    result = flux + decay * pressure / bottom_density
    char = np.asarray(
        np.real_if_close(result, tol=1000).real, dtype=np.float64
    )
    mode_count = oscillations + (pressure.real * char < 0.0).astype(np.int64)
    return char, mode_count


def _snap_characteristic(
    horizontal_wavenumber: npt.ArrayLike,
    *,
    omega: float,
    grid: _SnapLayerGrid,
    bottom_speed: float,
    bottom_density: float,
) -> npt.NDArray[np.float64]:
    char, _ = _snap_characteristic_and_count(
        horizontal_wavenumber,
        omega=omega,
        grid=grid,
        bottom_speed=bottom_speed,
        bottom_density=bottom_density,
    )
    return char


def snap_elastic_reflection_loss_factor(
    interface_speed: float,
    interface_density: float,
    bottom_density: float,
    bottom_compressional_speed: float,
    bottom_shear_speed: float,
    bottom_compressional_attenuation: float,
    bottom_shear_attenuation: float,
    horizontal_cosine: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Return the smooth-solid loss factor from SNAP ``REFL1/REFL2``."""

    positive = (
        interface_speed,
        interface_density,
        bottom_density,
        bottom_compressional_speed,
        bottom_shear_speed,
    )
    if any(value <= 0.0 for value in positive):
        raise ValueError("SNAP elastic reflection inputs must be positive")
    cosine = np.asarray(horizontal_cosine, dtype=np.float64)
    scale = 2.0 * np.pi * 8.68588
    compressional_speed = complex(
        bottom_compressional_speed,
        -bottom_compressional_attenuation
        * bottom_compressional_speed
        / scale,
    )
    shear_speed = complex(
        bottom_shear_speed,
        -bottom_shear_attenuation * bottom_shear_speed / scale,
    )
    argument = 1.0 - cosine**2
    signed_argument = np.copysign(
        np.maximum(np.abs(argument), 1.0e-30),
        argument,
    )
    incident_sine = np.sqrt(signed_argument.astype(np.complex128))
    shear_cosine_squared = ((shear_speed / interface_speed) * cosine) ** 2
    shear_sine = np.sqrt(1.0 - shear_cosine_squared)
    compressional_cosine_squared = (
        (compressional_speed / interface_speed) * cosine
    ) ** 2
    compressional_sine = np.sqrt(1.0 - compressional_cosine_squared)
    incident_impedance = interface_density * interface_speed / incident_sine
    compressional_impedance = (
        bottom_density * compressional_speed / compressional_sine
    )
    shear_impedance = bottom_density * shear_speed / shear_sine
    conversion = (1.0 - 2.0 * shear_cosine_squared) ** 2
    effective_impedance = (
        compressional_impedance * conversion
        + shear_impedance * (1.0 - conversion)
    )
    reflection = (
        (effective_impedance - incident_impedance)
        / (effective_impedance + incident_impedance)
    )
    return np.where(
        cosine <= 1.0,
        1.0 - np.abs(reflection) ** 2,
        2.0 * np.imag(reflection),
    ).astype(np.float64)


def _snap_mode_roots(
    environment: SnapEnvironment,
    frequency: float,
    grid: _SnapLayerGrid,
    *,
    scan_points: int | None,
) -> npt.NDArray[np.float64]:
    omega = 2.0 * np.pi * float(frequency)
    lower = omega / environment.bottom_compressional_speed
    upper = float(np.max(omega / grid.speeds))
    if not upper > lower:
        return np.zeros(0, dtype=np.float64)
    if scan_points is None:
        wkb_integral = float(
            np.sum(
                np.sqrt(np.maximum((omega / grid.speeds) ** 2 - lower**2, 0.0))
                * grid.thicknesses
            )
            / np.pi
        )
        estimated = max(1, int(wkb_integral) + 1)
        scan_points = max(4097, 32 * estimated + 1)
    if scan_points < 3:
        raise ValueError("SNAP root scan requires at least three points")
    epsilon = max(1.0e-12, (upper - lower) * 1.0e-10)
    samples = np.linspace(lower + epsilon, upper - epsilon, scan_points)
    values, counts = _snap_characteristic_and_count(
        samples,
        omega=omega,
        grid=grid,
        bottom_speed=environment.bottom_compressional_speed,
        bottom_density=environment.bottom_density,
    )
    # Collect bracket pairs [left, right] across the spectrum; adaptively
    # refine any interval where the Sturm-Liouville mode counter jumps by > 1
    # so near-cutoff or clustered modes are never missed.
    left_list: list[np.ndarray] = []
    right_list: list[np.ndarray] = []
    left_val_list: list[np.ndarray] = []

    single = (np.signbit(values[:-1]) != np.signbit(values[1:])) & (
        (counts[:-1] - counts[1:]) <= 1
    )
    if np.any(single):
        left_list.append(samples[:-1][single])
        right_list.append(samples[1:][single])
        left_val_list.append(values[:-1][single])

    multi_indices = np.flatnonzero((counts[:-1] - counts[1:]) > 1)
    pending: list[tuple[float, float]] = [
        (float(samples[i]), float(samples[i + 1])) for i in multi_indices
    ]
    for _ in range(18):
        if not pending:
            break
        next_pending: list[tuple[float, float]] = []
        for a, b in pending:
            if abs(b - a) <= 1.0e-13 * max(upper, 1.0):
                continue
            sub = np.linspace(a, b, 17)
            sv, sc = _snap_characteristic_and_count(
                sub,
                omega=omega,
                grid=grid,
                bottom_speed=environment.bottom_compressional_speed,
                bottom_density=environment.bottom_density,
            )
            sub_single = (np.signbit(sv[:-1]) != np.signbit(sv[1:])) & (
                (sc[:-1] - sc[1:]) <= 1
            )
            if np.any(sub_single):
                left_list.append(sub[:-1][sub_single])
                right_list.append(sub[1:][sub_single])
                left_val_list.append(sv[:-1][sub_single])
            for j in np.flatnonzero((sc[:-1] - sc[1:]) > 1):
                next_pending.append((float(sub[j]), float(sub[j + 1])))
        pending = next_pending

    if not left_list:
        return np.zeros(0, dtype=np.float64)
    left = np.concatenate(left_list).copy()
    right = np.concatenate(right_list).copy()
    left_value = np.concatenate(left_val_list).copy()
    for _ in range(52):
        midpoint = 0.5 * (left + right)
        midpoint_value = _snap_characteristic(
            midpoint,
            omega=omega,
            grid=grid,
            bottom_speed=environment.bottom_compressional_speed,
            bottom_density=environment.bottom_density,
        )
        move_left = np.signbit(left_value) == np.signbit(midpoint_value)
        left[move_left] = midpoint[move_left]
        left_value[move_left] = midpoint_value[move_left]
        right[~move_left] = midpoint[~move_left]
    roots = 0.5 * (left + right)
    roots = np.sort(roots)[::-1]
    return roots[: environment.maximum_modes]


def _mean_profile_speed(
    heights: npt.ArrayLike, speeds: npt.ArrayLike, terminal_depth: float
) -> float:
    depth = np.asarray(heights, dtype=np.float64).copy()
    values = np.asarray(speeds, dtype=np.float64)
    depth[-1] = terminal_depth
    return float(np.trapezoid(values, depth) / terminal_depth)


def _snap_eigenphase(wavenumber,omega,grid,bottom_speed,bottom_density):
    """Count pressure zeros and apply the decaying-fluid Robin load."""
    k=np.atleast_1d(np.asarray(wavenumber,dtype=float))
    pressure=np.zeros(k.size,complex);flux=np.ones(k.size,complex)
    nodes=np.zeros(k.size,dtype=int)
    for h,c,rho in zip(grid.thicknesses,grid.speeds,grid.densities):
        squared=(omega/c)**2-k*k
        q=np.sqrt(np.maximum(squared,0.))
        phase=np.arctan2(q*pressure.real,rho*flux.real)
        next_p,next_f=_propagate_snap_state(pressure,flux,k,omega=omega,speed=c,density=rho,thickness=h)
        propagating=squared>0
        nodes[propagating]+=(np.floor((phase[propagating]+q[propagating]*h)/np.pi)
            -np.floor(phase[propagating]/np.pi)).astype(int)
        evanescent=~propagating
        nodes[evanescent]+=((pressure.real[evanescent]*next_p.real[evanescent]<0)).astype(int)
        scale=np.maximum(abs(next_p),abs(next_f))
        if not np.isfinite(scale).all() or np.any(scale<=0):
            raise FloatingPointError("SNAP eigenphase propagation is non-finite")
        pressure,flux=next_p/scale,next_f/scale
    angle=np.mod(np.arctan2(pressure.real,flux.real),np.pi)+nodes*np.pi
    load=np.arctan2(np.ones(k.size),-np.sqrt(np.maximum(k*k-(omega/bottom_speed)**2,0.))/bottom_density)
    return angle-load


def _snap_phase_roots(environment,frequency,grid,scan_points):
    omega=2*np.pi*frequency;lower=omega/environment.bottom_compressional_speed
    upper=float(np.max(omega/grid.speeds))
    if upper<=lower:return np.zeros(0),0
    count=max(4097,64*int((upper-lower)*grid.boundaries[-1]/np.pi)+1) if scan_points is None else int(scan_points)
    if count<3:raise ValueError("SNAP phase scan requires at least three points")
    epsilon=max(1e-12,(upper-lower)*1e-10)
    samples=np.linspace(lower+epsilon,upper-epsilon,count)
    phases=_snap_eigenphase(samples,omega,grid,environment.bottom_compressional_speed,environment.bottom_density)
    if np.any(np.diff(phases)>1e-7):
        raise FloatingPointError("SNAP eigenphase scan is not monotone")
    total=max(0,int(np.floor(phases[0]/np.pi))+1)
    targets=np.arange(min(total,environment.maximum_modes))*np.pi
    indices=np.clip(np.searchsorted(-phases,-targets)-1,0,count-2)
    left=samples[indices].copy();right=samples[indices+1].copy()
    for _ in range(52):
        midpoint=(left+right)/2
        values=_snap_eigenphase(midpoint,omega,grid,environment.bottom_compressional_speed,environment.bottom_density)
        move=values>targets
        left[move]=midpoint[move];right[~move]=midpoint[~move]
    return (left+right)/2,total


def _snap_matched_shapes_and_loss(environment,frequency,roots,grid,complex_media=None,complex_bottom=None):
    """Two-sided physical modes, full fluid energy and overlap absorption."""
    if environment.bottom_shear_speed!=0 or np.any(environment.roughness!=0):
        raise ValueError("SNAP physical matched modes currently require smooth fluid boundaries")
    omega=2*np.pi*frequency;n=len(roots);size=len(grid.boundaries)
    match=int(np.argmin(grid.speeds[:grid.water_layer_count]))+1
    dtype=complex if complex_media is not None else float
    up_p=np.zeros((n,match+1),dtype=dtype);up_f=np.ones((n,match+1),dtype=dtype);up_log=np.zeros((n,match+1))
    down_p=np.empty((n,size-match),dtype=dtype);down_f=np.empty_like(down_p);down_log=np.empty((n,size-match))
    def normalized(p,f,log):
        scale=np.maximum(abs(p),abs(f))
        if not np.isfinite(scale).all() or np.any(scale<=0):
            raise FloatingPointError("SNAP matched mode state is zero or non-finite")
        return (p/scale if complex_media is not None else p.real/scale),(f/scale if complex_media is not None else f.real/scale),log+np.log(scale)
    p=np.zeros(n,complex);f=np.ones(n,complex);log=np.zeros(n)
    for index in range(match):
        speed=omega/complex_media[index] if complex_media is not None else grid.speeds[index]
        p,f=_propagate_snap_state(p,f,roots,omega=omega,speed=speed,density=grid.densities[index],thickness=grid.thicknesses[index])
        p,f,log=normalized(p,f,log)
        up_p[:,index+1],up_f[:,index+1],up_log[:,index+1]=p,f,log
    bottom_k=complex_bottom if complex_bottom is not None else omega/environment.bottom_compressional_speed
    decay=np.sqrt(roots*roots-bottom_k**2+0j)
    decay=np.where(decay.real<0,-decay,decay)
    if complex_media is None:decay=decay.real
    p=np.ones(n,complex);f=(-decay/environment.bottom_density).astype(complex);log=np.zeros(n)
    p,f,log=normalized(p,f,log)
    down_p[:,-1],down_f[:,-1],down_log[:,-1]=p,f,log
    for index in range(size-2,match-1,-1):
        speed=omega/complex_media[index] if complex_media is not None else grid.speeds[index]
        p,f=_propagate_snap_state(p,f,roots,omega=omega,speed=speed,density=grid.densities[index],thickness=-grid.thicknesses[index])
        p,f,log=normalized(p,f,log)
        down_p[:,index-match],down_f[:,index-match],down_log[:,index-match]=p,f,log
    up=np.stack((up_p[:,-1],up_f[:,-1]),axis=1);down=np.stack((down_p[:,0],down_f[:,0]),axis=1)
    multiplier=np.sum(up*np.conjugate(down),axis=1)/np.sum(abs(down)**2,axis=1)
    residual=abs(up[:,0]*down[:,1]-up[:,1]*down[:,0])/(np.linalg.norm(up,axis=1)*np.linalg.norm(down,axis=1))
    pressures=np.concatenate((up_p*np.exp(up_log-up_log[:,-1,None]),
        multiplier[:,None]*down_p[:,1:]*np.exp(down_log[:,1:]-down_log[:,0,None])),axis=1)
    fluxes=np.concatenate((up_f*np.exp(up_log-up_log[:,-1,None]),
        multiplier[:,None]*down_f[:,1:]*np.exp(down_log[:,1:]-down_log[:,0,None])),axis=1)
    if np.max(residual)>1e-8:raise FloatingPointError("SNAP physical mode matching residual is too large",float(np.max(residual)))
    energy=np.zeros(n,dtype=dtype);weighted_loss=np.zeros(n)
    if complex_media is not None:
        df=frequency*1e-5
        plus,plus_b=_snap_complex_media(environment,frequency+df,grid)
        minus,minus_b=_snap_complex_media(environment,frequency-df,grid)
        derivative_media=(plus-minus)/(4*np.pi*df)
        derivative_bottom=(plus_b-minus_b)/(4*np.pi*df)
        derivative_integral=np.zeros(n,complex)
    reference_speed=_mean_profile_speed(environment.water_heights,environment.water_speeds,environment.water_depth)
    beta_water=float(environment.attenuation[0])
    if beta_water==0 and environment.implicit_water_absorption:
        fs=frequency*frequency*1e-6
        beta_water=fs*(.11/(1+fs)+44/(4100+fs)+3e-4)*1e-3*reference_speed/frequency
    quadrature={}
    for index,(h,c,rho,region) in enumerate(zip(grid.thicknesses,grid.speeds,grid.densities,grid.regions)):
        cell=np.zeros(n,dtype=dtype)
        speed=omega/complex_media[index] if complex_media is not None else c
        phase=float(np.max(abs(np.sqrt((omega/speed)**2-roots*roots+0j)*h)))
        order=max(4,int(np.ceil(phase))+4)
        if order not in quadrature:
            points,weights=roots_legendre(order)
            quadrature[order]=((points+1)/2,weights/2)
        fractions,weights=quadrature[order]
        for position,weight in zip(fractions,weights):
            values,_=_propagate_snap_state(pressures[:,index],fluxes[:,index],roots,omega=omega,speed=speed,density=rho,thickness=h*position)
            cell+=weight*(values**2 if complex_media is not None else values.real**2)*h/rho
        energy+=cell
        if complex_media is not None:
            derivative_integral+=cell*complex_media[index]*derivative_media[index]
            continue
        if region==0:
            local_loss=beta_water*frequency/(reference_speed*8.68589)
        else:
            beta=float(environment.attenuation[1])
            if environment.sediment_profile_attenuations is not None:
                beta=float(np.interp((grid.boundaries[index]+grid.boundaries[index+1])/2-environment.water_depth,
                    environment.sediment_heights,environment.sediment_profile_attenuations))
            local_loss=abs(beta)*frequency/(c*8.68589)
        weighted_loss+=cell*local_loss/c
    tail=pressures[:,-1]**2/(2*environment.bottom_density*decay)
    energy+=tail
    if complex_media is not None:
        shapes=pressures[:,:grid.water_layer_count+1]/np.sqrt(energy[:,None])
        if not np.isfinite(shapes).all():raise FloatingPointError("SNAP complex bilinear normalization is non-finite")
        derivative_integral+=tail*complex_bottom*derivative_bottom
        group=1/(derivative_integral/(roots*energy)).real
        if not np.isfinite(group).all() or np.any(group<=0):raise FloatingPointError("SNAP modal group velocity is non-positive or non-finite")
        return shapes,-roots.imag,residual,group
    weighted_loss+=tail*abs(float(environment.attenuation[2]))*frequency/(8.68589*environment.bottom_compressional_speed**2)
    loss=omega/roots*weighted_loss/energy
    shapes=pressures[:,:grid.water_layer_count+1]/np.sqrt(energy[:,None])
    if not np.isfinite(shapes).all() or not np.isfinite(loss).all():raise FloatingPointError("SNAP physical mode normalization is non-finite")
    return shapes,loss,residual,None


def _snap_complex_media(environment,frequency,grid):
    omega=2*np.pi*frequency
    reference=_mean_profile_speed(environment.water_heights,environment.water_speeds,environment.water_depth)
    water_beta=float(environment.attenuation[0])
    if water_beta==0 and environment.implicit_water_absorption:
        fs=frequency*frequency*1e-6
        water_beta=fs*(.11/(1+fs)+44/(4100+fs)+3e-4)*1e-3*reference/frequency
    db_factor=20*np.log10(np.e)
    loss=np.full(len(grid.speeds),water_beta*frequency/(reference*db_factor))
    for i,region in enumerate(grid.regions):
        if region!=0:
            beta=float(environment.attenuation[1])
            if environment.sediment_profile_attenuations is not None:
                beta=float(np.interp((grid.boundaries[i]+grid.boundaries[i+1])/2-environment.water_depth,
                    environment.sediment_heights,environment.sediment_profile_attenuations))
            loss[i]=abs(beta)*frequency/(grid.speeds[i]*db_factor)
    media=omega/grid.speeds-1j*loss
    bottom=complex(omega/environment.bottom_compressional_speed,
        -abs(float(environment.attenuation[2]))*frequency/(environment.bottom_compressional_speed*db_factor))
    return media,bottom


def _snap_complex_matching(roots,omega,grid,media,bottom,bottom_density):
    match=int(np.argmin(grid.speeds[:grid.water_layer_count]))+1
    def normalize(p,f):
        scale=np.maximum(abs(p),abs(f))
        if not np.isfinite(scale).all() or np.any(scale<=0):raise FloatingPointError("SNAP complex matching state is non-finite")
        return p/scale,f/scale
    p=np.zeros(len(roots),complex);f=np.ones(len(roots),complex)
    for i in range(match):
        p,f=_propagate_snap_state(p,f,roots,omega=omega,speed=omega/media[i],density=grid.densities[i],thickness=grid.thicknesses[i])
        p,f=normalize(p,f)
    up_p,up_f=p,f
    decay=np.sqrt(roots*roots-bottom*bottom);decay=np.where(decay.real<0,-decay,decay)
    p=np.ones(len(roots),complex);f=-decay/bottom_density;p,f=normalize(p,f)
    for i in range(len(grid.thicknesses)-1,match-1,-1):
        p,f=_propagate_snap_state(p,f,roots,omega=omega,speed=omega/media[i],density=grid.densities[i],thickness=-grid.thicknesses[i])
        p,f=normalize(p,f)
    return up_p*f-up_f*p


def _snap_complex_roots(environment,frequency,grid,lossless):
    omega=2*np.pi*frequency;media,bottom=_snap_complex_media(environment,frequency,grid)
    roots=lossless.astype(complex)
    if not np.any(media.imag!=0) and bottom.imag==0:return roots,media,bottom
    gaps=np.r_[np.inf,abs(np.diff(lossless)),np.inf]
    limit=np.minimum(gaps[:-1],gaps[1:])*.45
    for fraction in (.25,.5,.75,1.):
        current_media=media.real+1j*media.imag*fraction
        current_bottom=complex(bottom.real,bottom.imag*fraction)
        for _ in range(24):
            value=_snap_complex_matching(roots,omega,grid,current_media,current_bottom,environment.bottom_density)
            if np.max(abs(value))<2e-12:break
            h=1e-7*np.maximum(abs(roots),1e-3)
            derivative=(_snap_complex_matching(roots+h,omega,grid,current_media,current_bottom,environment.bottom_density)
                -_snap_complex_matching(roots-h,omega,grid,current_media,current_bottom,environment.bottom_density))/(2*h)
            change=value/derivative
            change*=np.minimum(1.,limit/np.maximum(abs(change),1e-300))
            roots-=change
        residual=abs(_snap_complex_matching(roots,omega,grid,current_media,current_bottom,environment.bottom_density))
        if not np.isfinite(roots).all() or np.max(residual)>1e-9:
            raise FloatingPointError("SNAP complex root continuation did not converge",float(np.max(residual)))
    if np.any(roots.imag>1e-10):raise FloatingPointError("SNAP passive complex mode has positive outgoing attenuation sign")
    if len(roots)>1:
        distances=abs(roots[:,None]-roots[None,:])
        np.fill_diagonal(distances,np.inf)
        if np.min(distances)<1e-12:raise FloatingPointError("SNAP complex root continuation merged distinct modes")
    return roots,media,bottom


def _snap_cell_energy(
    p0: float,
    f0: float,
    horizontal_wavenumber: float,
    omega: float,
    speed: float,
    density: float,
    signed_thickness: float,
) -> float:
    """Exact analytic integral of phi(z)**2 / density across one homogeneous layer."""
    h = abs(signed_thickness)
    if h == 0.0:
        return 0.0
    direction = 1.0 if signed_thickness >= 0.0 else -1.0
    q2 = (omega / speed) ** 2 - horizontal_wavenumber * horizontal_wavenumber
    if abs(q2) * h * h < 1.0e-6:
        u1 = 0.5 * (1.0 - 1.0 / np.sqrt(3.0)) * signed_thickness
        u2 = 0.5 * (1.0 + 1.0 / np.sqrt(3.0)) * signed_thickness
        ka = np.asarray([horizontal_wavenumber], dtype=np.float64)
        pa = np.asarray([p0 + 0.0j], dtype=np.complex128)
        fa = np.asarray([f0 + 0.0j], dtype=np.complex128)
        p1, _ = _propagate_snap_state(
            pa, fa, ka, omega=omega, speed=speed, density=density, thickness=u1
        )
        p2, _ = _propagate_snap_state(
            pa, fa, ka, omega=omega, speed=speed, density=density, thickness=u2
        )
        return (
            0.5
            * h
            * (float(np.real(p1[0])) ** 2 + float(np.real(p2[0])) ** 2)
            / density
        )
    if q2 > 0.0:
        q = float(np.sqrt(q2))
        u = q * h
        a = p0
        b = direction * density * f0 / q
        val = (
            0.5 * h * (a * a + b * b)
            + (np.sin(2.0 * u) / (4.0 * q)) * (a * a - b * b)
            + (np.sin(u) ** 2 / q) * a * b
        )
        return max(0.0, float(val)) / density
    gamma = float(np.sqrt(-q2))
    u = gamma * h
    a = p0
    b = direction * density * f0 / gamma
    cp = 0.5 * (a + b)
    cm = 0.5 * (a - b)
    factor = -float(np.expm1(-2.0 * u)) / (2.0 * gamma)
    cp_term = 0.0 if cp == 0.0 else (cp * float(np.exp(u))) ** 2 * factor
    cm_term = cm * cm * factor
    val = cp_term + 2.0 * cp * cm * h + cm_term
    return max(0.0, float(val)) / density


def _snap_mode_shape_and_loss(
    environment: SnapEnvironment,
    frequency: float,
    horizontal_wavenumber: float,
    grid: _SnapLayerGrid,
) -> tuple[npt.NDArray[np.float64], float]:
    """Compute a mode eigenfunction and perturbation loss by two-sided shooting.

    Shooting solely downward through thick evanescent sediment layers excites
    the growing homogeneous branch ``exp(+kappa * z)`` from O(1e-15) root
    error, drowning out water-column normalization (``[Phys-C1]``). Shooting
    inward from both z = 0 (downward) and z = H (upward) to a matching
    boundary inside the minimum-speed propagating layer keeps evanescent
    modes strictly decaying away from the matching point, while computing
    water, sediment, bottom, elastic REFL2, and roughness losses uniformly
    across all modes (``[Phys-C2]``).
    """

    omega = 2.0 * np.pi * float(frequency)
    scalar_wavenumber = np.asarray([horizontal_wavenumber], dtype=np.float64)
    reference_speed = _mean_profile_speed(
        environment.water_heights,
        environment.water_speeds,
        environment.water_depth,
    )
    n_layers = len(grid.thicknesses)
    # Match inside the minimum-speed (guaranteed propagating) layer.
    min_speed_layer = int(np.argmin(grid.speeds))
    match_boundary = min_speed_layer + 1

    boundary_pressure = np.empty(grid.boundaries.size, dtype=np.float64)

    # 1. Downward sweep from z = 0 to z = boundaries[match_boundary].
    p_d = np.asarray([0.0 + 0.0j])
    f_d = np.asarray([1.0 + 0.0j])
    boundary_pressure[0] = 0.0
    surface_derivative = 1.0
    down_water_energy = 0.0
    down_water_slow = 0.0
    down_sed_energy = 0.0
    down_sed_slow = 0.0
    down_sed_atten_slow = 0.0
    water_bottom_flux = 0.0
    water_bottom_flux_side = "down"

    for index in range(match_boundary):
        thickness = float(grid.thicknesses[index])
        speed = float(grid.speeds[index])
        density = float(grid.densities[index])
        cell_energy = _snap_cell_energy(
            float(np.real(p_d[0])),
            float(np.real(f_d[0])),
            horizontal_wavenumber,
            omega,
            speed,
            density,
            thickness,
        )
        slow_energy = cell_energy * reference_speed / speed
        if grid.regions[index] == 0:
            down_water_energy += cell_energy
            down_water_slow += slow_energy
        else:
            down_sed_energy += cell_energy
            down_sed_slow += slow_energy
            if environment.sediment_profile_attenuations is not None:
                midpoint_depth = (
                    0.5 * (grid.boundaries[index] + grid.boundaries[index + 1])
                    - environment.water_depth
                )
                sed_atten = float(
                    np.interp(
                        midpoint_depth,
                        environment.sediment_heights,
                        environment.sediment_profile_attenuations,
                    )
                )
                down_sed_atten_slow += abs(sed_atten) * slow_energy / speed
        p_d, f_d = _propagate_snap_state(
            p_d,
            f_d,
            scalar_wavenumber,
            omega=omega,
            speed=speed,
            density=density,
            thickness=thickness,
        )
        boundary_pressure[index + 1] = float(np.real(p_d[0]))
        if index + 1 == grid.water_layer_count:
            water_bottom_flux = float(np.real(f_d[0]))
            water_bottom_flux_side = "down"
        scale = max(float(abs(p_d[0])), float(abs(f_d[0])))
        if scale > 1.0e6:
            p_d /= scale
            f_d /= scale
            boundary_pressure[: index + 2] /= scale
            surface_derivative /= scale
            if index + 1 >= grid.water_layer_count:
                water_bottom_flux /= scale
            inv_sq = 1.0 / (scale * scale)
            down_water_energy *= inv_sq
            down_water_slow *= inv_sq
            down_sed_energy *= inv_sq
            down_sed_slow *= inv_sq
            down_sed_atten_slow *= inv_sq

    # 2. Upward sweep from z = H_w + H_s to z = boundaries[match_boundary].
    decay = np.sqrt(
        max(
            horizontal_wavenumber**2
            - (omega / environment.bottom_compressional_speed) ** 2,
            0.0,
        )
    )
    p_u = np.asarray([1.0 + 0.0j])
    f_u = np.asarray(
        [-decay / environment.bottom_density + 0.0j], dtype=np.complex128
    )
    bottom_pressure = 1.0
    if decay > 0.0:
        up_bottom_energy = 1.0 / (2.0 * environment.bottom_density * decay)
        up_bottom_slow = (
            up_bottom_energy
            * reference_speed
            / environment.bottom_compressional_speed
        )
    else:
        up_bottom_energy = 0.0
        up_bottom_slow = 0.0
    up_water_energy = 0.0
    up_water_slow = 0.0
    up_sed_energy = 0.0
    up_sed_slow = 0.0
    up_sed_atten_slow = 0.0
    recorded_water_bottom_up = False
    if match_boundary < grid.water_layer_count and n_layers == grid.water_layer_count:
        water_bottom_flux = float(np.real(f_u[0]))
        water_bottom_flux_side = "up"
        recorded_water_bottom_up = True

    if match_boundary == n_layers:
        boundary_pressure[-1] = bottom_pressure
    for index in range(n_layers - 1, match_boundary - 1, -1):
        if index == n_layers - 1:
            boundary_pressure[n_layers] = float(np.real(p_u[0]))
        thickness = float(grid.thicknesses[index])
        speed = float(grid.speeds[index])
        density = float(grid.densities[index])
        cell_energy = _snap_cell_energy(
            float(np.real(p_u[0])),
            float(np.real(f_u[0])),
            horizontal_wavenumber,
            omega,
            speed,
            density,
            -thickness,
        )
        slow_energy = cell_energy * reference_speed / speed
        if grid.regions[index] == 0:
            up_water_energy += cell_energy
            up_water_slow += slow_energy
        else:
            up_sed_energy += cell_energy
            up_sed_slow += slow_energy
            if environment.sediment_profile_attenuations is not None:
                midpoint_depth = (
                    0.5 * (grid.boundaries[index] + grid.boundaries[index + 1])
                    - environment.water_depth
                )
                sed_atten = float(
                    np.interp(
                        midpoint_depth,
                        environment.sediment_heights,
                        environment.sediment_profile_attenuations,
                    )
                )
                up_sed_atten_slow += abs(sed_atten) * slow_energy / speed
        p_u, f_u = _propagate_snap_state(
            p_u,
            f_u,
            scalar_wavenumber,
            omega=omega,
            speed=speed,
            density=density,
            thickness=-thickness,
        )
        if index > match_boundary:
            boundary_pressure[index] = float(np.real(p_u[0]))
        if index == grid.water_layer_count and match_boundary < grid.water_layer_count:
            water_bottom_flux = float(np.real(f_u[0]))
            water_bottom_flux_side = "up"
            recorded_water_bottom_up = True
        scale = max(float(abs(p_u[0])), float(abs(f_u[0])))
        if scale > 1.0:
            p_u /= scale
            f_u /= scale
            bottom_pressure /= scale
            if recorded_water_bottom_up:
                water_bottom_flux /= scale
            start_rec = max(index, match_boundary + 1)
            if start_rec <= n_layers:
                boundary_pressure[start_rec:] /= scale
            inv_sq = 1.0 / (scale * scale)
            up_bottom_energy *= inv_sq
            up_bottom_slow *= inv_sq
            up_water_energy *= inv_sq
            up_water_slow *= inv_sq
            up_sed_energy *= inv_sq
            up_sed_slow *= inv_sq
            up_sed_atten_slow *= inv_sq

    # 3. Collinear matching at match_boundary: (p_d, f_d) ~ lam * (p_u, f_u).
    u_norm_sq = float(np.real(p_u[0])) ** 2 + float(np.real(f_u[0])) ** 2
    if not u_norm_sq > 0.0:
        raise ForwardModelRejected("SNAP upward shooting produced zero state")
    lam = (
        float(np.real(p_d[0])) * float(np.real(p_u[0]))
        + float(np.real(f_d[0])) * float(np.real(f_u[0]))
    ) / u_norm_sq
    lam_sq = lam * lam

    if match_boundary < n_layers:
        boundary_pressure[match_boundary + 1 :] *= lam
    bottom_pressure *= lam
    if water_bottom_flux_side == "up":
        water_bottom_flux *= lam

    water_energy = down_water_energy + lam_sq * up_water_energy
    water_slow_energy = down_water_slow + lam_sq * up_water_slow
    sediment_energy = down_sed_energy + lam_sq * up_sed_energy
    sediment_slow_energy = down_sed_slow + lam_sq * up_sed_slow
    sediment_attenuation_slow_energy = (
        down_sed_atten_slow + lam_sq * up_sed_atten_slow
    )
    bottom_energy = lam_sq * up_bottom_energy
    bottom_slow_energy = lam_sq * up_bottom_slow

    total_energy = water_energy + sediment_energy + bottom_energy
    if not total_energy > 0.0:
        raise ForwardModelRejected("SNAP produced a zero-norm mode")
    normalization = 1.0 / np.sqrt(total_energy)
    boundary_pressure *= normalization
    bottom_pressure *= normalization
    surface_derivative *= normalization
    water_bottom_flux *= normalization

    phase_factor = omega / (reference_speed * horizontal_wavenumber)
    attenuation_weights = phase_factor * np.asarray(
        [
            water_slow_energy,
            sediment_slow_energy,
            bottom_slow_energy,
        ]
    ) / total_energy
    beta_water = float(environment.attenuation[0])
    if beta_water == 0.0 and environment.implicit_water_absorption:
        frequency_squared = frequency**2 * 1.0e-6
        db_per_km = frequency_squared * (
            0.11 / (1.0 + frequency_squared)
            + 44.0 / (4100.0 + frequency_squared)
            + 3.0e-4
        )
        beta_water = db_per_km * 1.0e-3 * reference_speed / frequency
    mean_sediment_speed = (
        _mean_profile_speed(
            environment.sediment_heights,
            environment.sediment_speeds,
            environment.sediment_thickness,
        )
        if environment.sediment_thickness > 0.0
        else 1.0
    )
    loss = (
        beta_water
        * frequency
        * attenuation_weights[0]
        / (reference_speed * 8.68589)
    )
    if environment.sediment_thickness > 0.0:
        if environment.sediment_profile_attenuations is None:
            loss += (
                abs(float(environment.attenuation[1]))
                * frequency
                * attenuation_weights[1]
                / (mean_sediment_speed * 8.68589)
            )
        else:
            loss += (
                frequency
                * phase_factor
                * sediment_attenuation_slow_energy
                / (total_energy * 8.68589)
            )
    if environment.bottom_shear_speed > 0.0:
        interface_speed = float(grid.speeds[-1])
        interface_density = float(grid.densities[-1])
        horizontal_cosine = (
            horizontal_wavenumber * interface_speed / omega
        )
        reflection_loss = float(
            snap_elastic_reflection_loss_factor(
                interface_speed,
                interface_density,
                environment.bottom_density,
                environment.bottom_compressional_speed,
                environment.bottom_shear_speed,
                float(environment.attenuation[2]),
                float(environment.attenuation[3]),
                horizontal_cosine,
            )
        )
        incident_vertical_squared = (
            (omega / interface_speed) ** 2
            - horizontal_wavenumber**2
        )
        bottom_vertical_squared = (
            horizontal_wavenumber**2
            - (omega / environment.bottom_compressional_speed) ** 2
        )
        if incident_vertical_squared > 0.0:
            elastic_factor = 1.0 + (
                interface_density / environment.bottom_density
            ) ** 2 * bottom_vertical_squared / incident_vertical_squared
            loss += (
                bottom_pressure**2
                / interface_density
                * np.sqrt(incident_vertical_squared)
                / (8.0 * horizontal_wavenumber)
                * elastic_factor
                * reflection_loss
            )
        else:
            loss += (
                abs(float(environment.attenuation[2]))
                * frequency
                * attenuation_weights[2]
                / (environment.bottom_compressional_speed * 8.68589)
            )
    else:
        loss += (
            abs(float(environment.attenuation[2]))
            * frequency
            * attenuation_weights[2]
            / (environment.bottom_compressional_speed * 8.68589)
        )
    surface_vertical_wavenumber = np.sqrt(
        max(
            (omega / float(grid.speeds[0])) ** 2
            - horizontal_wavenumber**2,
            0.0,
        )
    )
    bottom_vertical_wavenumber = np.sqrt(
        max(
            (
                omega
                / float(grid.speeds[grid.water_layer_count - 1])
            )
            ** 2
            - horizontal_wavenumber**2,
            0.0,
        )
    )
    bottom_derivative = water_bottom_flux
    water_bottom_pressure = boundary_pressure[grid.water_layer_count]
    surface_scattering = (
        float(environment.roughness[0]) ** 2
        * surface_vertical_wavenumber
        * surface_derivative**2
        / (2.0 * horizontal_wavenumber)
    )
    bottom_scattering = (
        float(environment.roughness[1]) ** 2
        * bottom_vertical_wavenumber
        / (2.0 * horizontal_wavenumber)
        * (
            bottom_derivative**2
            + (
                water_bottom_pressure
                * bottom_vertical_wavenumber
            )
            ** 2
        )
    )
    loss += surface_scattering + bottom_scattering
    return boundary_pressure[: grid.water_layer_count + 1], float(loss)


def solve_snap_modes(
    environment: SnapEnvironment,
    frequency: float,
    *,
    maximum_step: float = 0.5,
    scan_points: int | None = None,
    mode_policy: str = "legacy",
) -> SnapModes:
    """Solve the fluid-layer SNAP normal modes for one frequency.

    The pressure-release surface and decaying compressional bottom conditions
    are applied with unified two-sided shooting.  As in the original SNAP, a
    nonzero bottom shear speed leaves those real roots unchanged and replaces
    the fluid-bottom absorption term with the smooth-solid ``REFL2`` loss.
    """

    if not np.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("SNAP frequency must be positive")
    if not np.isfinite(environment.bottom_compressional_speed) or environment.bottom_compressional_speed <= 0.0:
        raise ValueError("SNAP bottom compressional speed must be positive")
    if not np.isfinite(environment.bottom_density) or environment.bottom_density <= 0.0:
        raise ValueError("SNAP bottom density must be positive")
    if not np.isfinite(maximum_step) or maximum_step <= 0:
        raise ValueError("SNAP maximum_step must be finite and positive")
    if scan_points is not None:
        if not np.isfinite(scan_points) or int(scan_points) != scan_points or scan_points < 3:
            raise ValueError("SNAP scan_points must be an integer >= 3")
        scan_points = int(scan_points)
    grid = _snap_layer_grid(environment, maximum_step)
    if mode_policy not in {"legacy", "physical", "perturbative"}:
        raise ValueError("Unknown SNAP mode policy")
    if mode_policy != "legacy":
        if environment.bottom_shear_speed != 0 or np.any(environment.roughness != 0):
            raise ValueError("SNAP physical matched modes currently require smooth fluid boundaries")
        roots, total = _snap_phase_roots(environment, float(frequency), grid, scan_points)
        if not roots.size:
            return SnapModes(
                float(frequency),
                roots,
                np.zeros(0),
                grid.boundaries[: grid.water_layer_count + 1],
                np.zeros((0, grid.water_layer_count + 1)),
                mode_policy=mode_policy,
                total_mode_count=total,
                matching_residuals=np.zeros(0),
            )
        complex_roots = None
        if mode_policy == "physical":
            complex_roots, media, bottom = _snap_complex_roots(environment, float(frequency), grid, roots)
            shapes, losses, residuals, group = _snap_matched_shapes_and_loss(
                environment, float(frequency), complex_roots, grid, media, bottom
            )
            roots = complex_roots.real
        else:
            shapes, losses, residuals, group = _snap_matched_shapes_and_loss(
                environment, float(frequency), roots, grid
            )
        shapes[1::2] *= -1
        return SnapModes(
            float(frequency),
            roots,
            losses,
            grid.boundaries[: grid.water_layer_count + 1],
            shapes,
            mode_policy=mode_policy,
            total_mode_count=total,
            matching_residuals=residuals,
            complex_wavenumbers=complex_roots,
            group_velocities=group,
        )
    roots = _snap_mode_roots(
        environment,
        float(frequency),
        grid,
        scan_points=scan_points,
    )
    shapes = np.empty(
        (roots.size, grid.water_layer_count + 1), dtype=np.float64
    )
    losses = np.empty(roots.size, dtype=np.float64)
    for index, root in enumerate(roots):
        shapes[index], losses[index] = _snap_mode_shape_and_loss(
            environment, float(frequency), float(root), grid
        )
    # EIGVEC orients the first propagating part of odd-order modes positive
    # and even-order modes negative.  A single-sector field is insensitive
    # to this sign, but SNAPRD requires a consistent orientation when it
    # interpolates eigenfunctions from two independently solved sectors.
    shapes[1::2] *= -1.0
    return SnapModes(
        frequency=float(frequency),
        horizontal_wavenumbers=roots,
        attenuation=losses,
        water_depths=grid.boundaries[: grid.water_layer_count + 1],
        mode_shapes=shapes,
    )


def snap_out_of_plane_geometry(
    environment: SnapEnvironment,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return receiver depths and per-receiver ranges from ``FIELD:geom``."""

    count = environment.receiver_depths.size
    if count < 1 or environment.receiver_ranges.size < 1:
        raise ValueError("SNAP out-of-plane geometry requires receivers and ranges")
    mode = environment.options.coordinate_mode
    shape = environment.array_shape
    z_coordinates = environment.receiver_depths.astype(np.float64).copy()
    x_input = environment.array_x
    y_input = environment.array_y
    x_coordinates = np.empty(count, dtype=np.float64)
    y_coordinates = np.empty(count, dtype=np.float64)
    transformed_depths = np.empty(count, dtype=np.float64)

    if mode == 0:
        length = float(shape[0])
        if length == 0.0:
            raise ValueError("SNAP parabolic array length cannot be zero")
        axial_length = length - (8.0 / 3.0) * shape[1] ** 2 / length
    elif mode == 1:
        if x_input.shape != (count,):
            raise ValueError("SNAP x-coordinate count does not match receivers")
        length = float(x_input[-1])
        if length == 0.0:
            raise ValueError("SNAP explicit array length cannot be zero")
        axial_length = length * (
            1.0 - (8.0 / 3.0) * (shape[1] / length) ** 2
        )
    else:
        length = axial_length = 1.0

    angles = np.deg2rad(shape[2:5])
    cosines = np.cos(angles)
    sines = np.sin(angles)

    for index in range(count):
        if mode == 3:
            x_coordinates[index] = x_input[index]
            y_coordinates[index] = y_input[index]
            transformed_depths[index] = z_coordinates[index]
            continue
        if mode == 2:
            z_value = x_input[index]
            x_value = y_input[index]
            y_value = 0.0
        else:
            if mode == 0:
                z_value = (
                    (z_coordinates[index] - z_coordinates[0])
                    * axial_length
                    / length
                )
            else:
                z_value = x_input[index] * axial_length / length
            fraction = z_value / axial_length
            x_value = 4.0 * shape[1] * (fraction - fraction**2)
            y_value = 0.0

        x_prime = x_value * cosines[0] - y_value * sines[0]
        y_prime = x_value * sines[0] + y_value * cosines[0]
        z_second = z_value * cosines[1] - x_prime * sines[1]
        x_second = z_value * sines[1] + x_prime * cosines[1]
        x_final = x_second * cosines[2] - y_prime * sines[2]
        y_final = x_second * sines[2] + y_prime * cosines[2]
        transformed_depths[index] = z_coordinates[0] + z_second
        x_coordinates[index] = x_final
        y_coordinates[index] = y_final

    ranges = np.sqrt(
        (
            environment.receiver_ranges[None, :]
            + x_coordinates[:, None]
        )
        ** 2
        + y_coordinates[:, None] ** 2
    )
    return transformed_depths, ranges


def snap_modal_field(
    environment: SnapEnvironment,
    modes: SnapModes,
) -> npt.NDArray[np.complex128]:
    """Assemble a SNAP field with the legacy ``FIELD/PRESSR`` convention."""

    if environment.options.multiple_beams:
        single_environment = deepcopy(environment)
        single_environment.options = replace(
            environment.options,
            multiple_beams=False,
        )
        return snap_modal_field(single_environment, modes)
    if environment.options.multistatic:
        repeater_depth, repeater_range = environment.multiple_geometry[:2]
        if repeater_depth <= 0.0 or repeater_range <= 0.0:
            raise ValueError(
                "SNAP multistatic repeater depth and range must be positive"
            )
        single_options = replace(
            environment.options,
            multistatic=False,
        )
        repeater_to_receivers = deepcopy(environment)
        repeater_to_receivers.options = single_options
        repeater_to_receivers.source_depths = np.asarray(
            [repeater_depth], dtype=np.float64
        )
        first_leg = snap_modal_field(repeater_to_receivers, modes)

        source_to_repeater = deepcopy(environment)
        source_to_repeater.options = single_options
        source_to_repeater.receiver_depths = np.asarray(
            [repeater_depth], dtype=np.float64
        )
        source_to_repeater.receiver_ranges = np.asarray(
            [repeater_range], dtype=np.float64
        )
        source_to_repeater.receiver_range_offsets = np.zeros(
            1, dtype=np.float64
        )
        source_to_repeater.receiver_time_offsets = np.zeros(
            1, dtype=np.float64
        )
        second_leg = snap_modal_field(source_to_repeater, modes)[0, 0]
        return first_leg * second_leg
    source_modes = modes.amplitudes(environment.source_depths)
    if environment.options.multiple_source_spectrum:
        matches = np.flatnonzero(
            np.abs(environment.frequencies - modes.frequency) < 0.05
        )
        if matches.size != 1:
            raise ValueError(
                "SNAP source spectrum does not identify the mode frequency"
            )
        frequency_index = int(matches[0])
        expected = (
            environment.frequencies.size,
            environment.source_depths.size,
        )
        if environment.source_spectrum.shape != expected:
            raise ValueError(f"SNAP source spectrum must have shape {expected}")
        source_amplitudes = np.sum(
            source_modes
            * (
                np.conjugate(environment.source_spectrum[frequency_index])[None, :]
                if modes.mode_policy != "legacy"
                else environment.source_spectrum[frequency_index][None, :]
            ),
            axis=1,
        )
    else:
        source_amplitudes = np.sum(source_modes, axis=1)
    if environment.options.out_of_plane:
        receiver_depths, receiver_range_grid = snap_out_of_plane_geometry(
            environment
        )
    else:
        receiver_depths = environment.receiver_depths
        receiver_range_grid = np.broadcast_to(
            environment.receiver_ranges,
            (
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
        )
    receiver_modes = modes.amplitudes(receiver_depths)
    range_count = environment.receiver_ranges.size
    result = np.empty(
        (environment.receiver_depths.size, range_count),
        dtype=np.complex128,
    )
    offset = np.pi / 4.0
    for receiver_index in range(environment.receiver_depths.size):
        ranges = receiver_range_grid[receiver_index].astype(
            np.float64
        ).copy()
        if (
            not environment.options.out_of_plane
            and environment.options.tilted_array
            and result.shape[0] > 1
        ):
            ranges += (
                environment.array_tilt
                * receiver_index
                / (result.shape[0] - 1)
            )
        if (
            not environment.options.out_of_plane
            and environment.options.range_offsets
        ):
            ranges += environment.receiver_range_offsets[receiver_index]
        if np.any(ranges <= 0.0):
            raise ValueError("SNAP receiver ranges must be positive")
        modal_product = (
            source_amplitudes
            * receiver_modes[:, receiver_index]
            / np.sqrt(modes.horizontal_wavenumbers)
        )[:, None]
        decay = np.exp(-modes.attenuation[:, None] * ranges[None, :])
        if modes.mode_policy != "legacy":
            weights = (source_amplitudes * receiver_modes[:, receiver_index])[:, None]
            transfer = 1j * np.pi * weights * hankel2(
                0, (modes.horizontal_wavenumbers - 1j * modes.attenuation)[:, None] * ranges
            )
            result[receiver_index] = (
                1j * np.sqrt(np.sum(abs(transfer) ** 2, axis=0))
                if environment.options.incoherent_modes
                else np.sum(transfer, axis=0)
            )
        elif environment.options.incoherent_modes:
            summed = np.sqrt(np.sum((modal_product * decay) ** 2, axis=0))
            pressure = -1j * summed * np.sqrt(2.0 * np.pi / ranges)
            result[receiver_index] = np.conjugate(pressure)
        else:
            summed = np.sum(
                np.exp(
                    1j
                    * (
                        modes.horizontal_wavenumbers[:, None]
                        * ranges[None, :]
                        - offset
                    )
                )
                * modal_product
                * decay,
                axis=0,
            )
            pressure = -1j * summed * np.sqrt(2.0 * np.pi / ranges)
            result[receiver_index] = np.conjugate(pressure)
        if environment.options.time_offsets:
            result[receiver_index] *= np.exp(
                1j
                * 2.0
                * np.pi
                * modes.frequency
                * environment.receiver_time_offsets[receiver_index]
            )
    return result


def snap_multiple_beam_fields(
    environment: SnapEnvironment,
    modes: SnapModes,
) -> npt.NDArray[np.complex128]:
    """Return the two source fields used by SNAP's ``mbeam`` objective.

    The result has shape ``(source, depth, range)``.  Historical
    ``snapinit.f`` reads a relative-power value for the second source but
    computes and then discards its scale factor, so both columns remain
    unscaled here as well.
    """

    if not environment.options.multiple_beams:
        raise ValueError("SNAP multiple-beam fields require the b option")
    if environment.multiple_geometry.shape != (4,):
        raise ValueError("SNAP second-source geometry must contain four values")
    second_range, second_depth, second_angle, _ = (
        environment.multiple_geometry
    )
    if second_range <= 0.0 or second_depth <= 0.0:
        raise ValueError("SNAP second-source range and depth must be positive")

    primary = snap_modal_field(environment, modes)
    secondary_environment = deepcopy(environment)
    secondary_environment.receiver_ranges[0] = second_range
    secondary_environment.source_depths[0] = second_depth
    secondary_environment.array_shape[4] = second_angle
    secondary = snap_modal_field(secondary_environment, modes)
    return np.stack([primary, secondary], axis=0)


class SnapForwardModel:
    """Fluid normal-mode SNAP forward model."""

    name = "snap"

    def __init__(
        self, environment: SnapEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters
        self.multiple_beam_subspace = environment.options.multiple_beams
        self._initialized = False
        self._mode_cache: dict[float, SnapModes] = {}
        geometry_parameters = {
            8,
            9,
            15,
            19,
            21,
            22,
            23,
            25,
            26,
            28,
            29,
        }
        if environment.options.fixed_bathymetry_modes:
            geometry_parameters.add(1)
        self._reuse_modes = all(
            spec.physical_index in geometry_parameters
            for spec in parameters.parameters
        )

    def initialize(self) -> None:
        if self.environment.frequencies.size < 1:
            raise ValueError("SNAP requires at least one frequency")
        self._initialized = True

    def predict(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        """Return the primary-source field in canonical response layout."""

        return self._predict_fields(parameters, multiple_beams=False)

    def predict_subspace(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        """Return both source fields as ``(source, frequency, depth, range)``."""

        if not self.multiple_beam_subspace:
            raise ValueError("SNAP multiple-beam subspace requires the b option")
        return self._predict_fields(parameters, multiple_beams=True)

    def _predict_fields(
        self,
        parameters: Sequence[float],
        *,
        multiple_beams: bool,
    ) -> npt.NDArray[np.complex128]:
        if not self._initialized:
            self.initialize()
        try:
            environment = self.environment.with_parameters(
                self.parameters, parameters
            )
        except ValueError as error:
            raise ForwardModelRejected(str(error)) from error
        pressure_scaling = (
            environment.options.pressure_scaling
            or any(
                spec.physical_index == 22
                for spec in self.parameters.parameters
            )
        )
        field_shape = (
            environment.frequencies.size,
            environment.receiver_depths.size,
            environment.receiver_ranges.size,
        )
        response = np.empty(
            ((2,) + field_shape) if multiple_beams else field_shape,
            dtype=np.complex128,
        )
        for frequency_index, frequency in enumerate(environment.frequencies):
            frequency_value = float(frequency)
            modes = self._mode_cache.get(frequency_value)
            if modes is None or not self._reuse_modes:
                try:
                    modes = solve_snap_modes(environment, frequency_value)
                except ValueError as error:
                    raise ForwardModelRejected(str(error)) from error
                if self._reuse_modes:
                    self._mode_cache[frequency_value] = modes
            if modes.count == 0:
                raise ForwardModelRejected(
                    f"SNAP found no trapped modes at {frequency:g} Hz"
                )
            try:
                if multiple_beams:
                    response[:, frequency_index] = snap_multiple_beam_fields(
                        environment,
                        modes,
                    )
                    selected = response[:, frequency_index]
                else:
                    response[frequency_index] = snap_modal_field(
                        environment,
                        modes,
                    )
                    selected = response[frequency_index]
            except ValueError as error:
                raise ForwardModelRejected(str(error)) from error
            if pressure_scaling:
                factor = environment.source_factors[frequency_index]
                selected *= 10.0 ** (factor / 20.0)
            if environment.time_delay != 0.0:
                selected *= np.exp(
                    1j
                    * 2.0
                    * np.pi
                    * float(frequency)
                    * environment.time_delay
                )
        if not np.all(np.isfinite(response)):
            raise ForwardModelRejected("SNAP produced a non-finite field")
        return response


def _values(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"SNAP input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"SNAP {label} requires {minimum} values")
    return values, cursor + 1


def _consume_values(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[npt.NDArray[np.float64], int]:
    collected: list[float] = []
    while len(collected) < count:
        values, cursor = _values(records, cursor, label)
        collected.extend(values)
    return np.asarray(collected[:count], dtype=np.float64), cursor


def _fortran_nint(value: float) -> int:
    return int(np.floor(value + 0.5))


def parse_snap_records(
    records: Sequence[str], common_options: LegacyOptions
) -> ParsedSnap:
    """Parse SNAP model records following the shared compatibility header."""

    if not records:
        raise LegacyInputError("SNAP model section is empty")
    cursor = 0
    try:
        numeric_fields(records[0])
        options = parse_snap_options("")
    except LegacyInputError:
        options = parse_snap_options(records[0])
        cursor = 1

    values, cursor = _values(records, cursor, "frequency count")
    frequency_count = int(values[0])
    maximum_modes = int(values[1]) if len(values) >= 2 else 500
    if maximum_modes <= 0:
        maximum_modes = 500
    if frequency_count > 0:
        frequencies, cursor = _consume_values(
            records, cursor, frequency_count, "frequencies"
        )
    else:
        values, cursor = _values(records, cursor, "frequency band", 3)
        delta_frequency, minimum_frequency, maximum_frequency = values[:3]
        first = max(1, _fortran_nint(minimum_frequency / delta_frequency)) + 1
        last = _fortran_nint(maximum_frequency / delta_frequency) + 1
        minimum_frequency = (first - 1) * delta_frequency
        count = last - first + 1
        frequencies = minimum_frequency + np.arange(count) * delta_frequency

    values, cursor = _values(records, cursor, "water header", 4)
    water_depth = values[0]
    roughness = np.asarray(values[1:3], dtype=np.float64)
    attenuation = np.zeros(4, dtype=np.float64)
    attenuation[0] = 0.0 if values[3] >= 0.1 else values[3]
    water_heights: list[float] = []
    water_speeds: list[float] = []
    while True:
        values, cursor = _values(records, cursor, "water profile", 2)
        water_heights.append(values[0])
        water_speeds.append(values[1])
        if values[0] == water_depth:
            break

    values, cursor = _values(records, cursor, "sediment header", 3)
    sediment_thickness, sediment_density = values[:2]
    attenuation[1] = values[2]
    sediment_heights: list[float] = []
    sediment_speeds: list[float] = []
    if sediment_thickness > 0:
        while True:
            values, cursor = _values(records, cursor, "sediment profile", 2)
            sediment_heights.append(values[0])
            sediment_speeds.append(values[1])
            if values[0] == sediment_thickness:
                break
    else:
        sediment_density = 0.0
        attenuation[1] = 0.0

    values, cursor = _values(records, cursor, "bottom P parameters", 3)
    bottom_density, attenuation[2], bottom_compressional_speed = values[:3]
    values, cursor = _values(records, cursor, "bottom S parameters", 2)
    attenuation[3], bottom_shear_speed = values[:2]

    grain_size = None
    if options.grain_size:
        values, cursor = _values(records, cursor, "grain size")
        grain_size = values[0]

    if options.multiple_sources:
        values, cursor = _values(records, cursor, "source-depth grid", 3)
        first_depth, last_depth = values[:2]
        signed_count = int(values[2])
        source_count = abs(signed_count)
        if signed_count > 0:
            source_depths = np.linspace(
                first_depth, last_depth, source_count, dtype=np.float64
            )
        else:
            source_depths, cursor = _consume_values(
                records, cursor, source_count, "individual source depths"
            )
    else:
        values, cursor = _values(records, cursor, "source depth")
        source_depths = np.asarray([values[0]], dtype=np.float64)

    multiple_geometry = np.zeros(4, dtype=np.float64)
    if options.multistatic:
        values, cursor = _values(records, cursor, "multistatic geometry", 2)
        multiple_geometry[:2] = values[:2]
    if options.multiple_beams:
        values, cursor = _values(records, cursor, "second-source geometry", 4)
        multiple_geometry[:] = values[:4]

    values, cursor = _values(records, cursor, "receiver-depth grid", 3)
    first_depth, last_depth = values[:2]
    signed_count = int(values[2])
    receiver_count = abs(signed_count)
    array_tilt = (
        values[3]
        if options.tilted_array and len(values) >= 4
        else 0.0
    )
    range_offsets = np.zeros(receiver_count, dtype=np.float64)
    time_offsets = np.zeros(receiver_count, dtype=np.float64)
    if options.range_offsets:
        range_offsets, cursor = _consume_values(
            records, cursor, receiver_count, "receiver range offsets"
        )
    if options.time_offsets:
        time_offsets, cursor = _consume_values(
            records, cursor, receiver_count, "receiver time offsets"
        )
    if signed_count > 0:
        receiver_depths = np.linspace(
            first_depth, last_depth, receiver_count, dtype=np.float64
        )
    else:
        receiver_depths, cursor = _consume_values(
            records, cursor, receiver_count, "individual receiver depths"
        )

    array_x = np.zeros(receiver_count, dtype=np.float64)
    array_y = np.zeros(receiver_count, dtype=np.float64)
    array_shape = np.zeros(5, dtype=np.float64)
    if options.out_of_plane:
        if options.coordinate_mode >= 1:
            for index in range(receiver_count):
                values, cursor = _values(
                    records, cursor, "array coordinate", 2
                )
                array_x[index], array_y[index] = values[:2]
        first_shape, cursor = _consume_values(
            records, cursor, 2, "array shape"
        )
        second_shape, cursor = _consume_values(
            records, cursor, 3, "array shape"
        )
        array_shape[:] = np.concatenate((first_shape, second_shape))
        if options.coordinate_mode == 0:
            receiver_depths = np.linspace(
                first_depth,
                first_depth + array_shape[0],
                receiver_count,
                dtype=np.float64,
            )

    uses_explicit_ranges = (
        common_options.iopt[2] in {1, 3, 4}
        or common_options.iopt[13] == 1
    )
    if uses_explicit_ranges:
        values, cursor = _values(records, cursor, "range count")
        signed_range_count = int(values[0])
        range_count = abs(signed_range_count)
        if signed_range_count > 0:
            receiver_ranges, cursor = _consume_values(
                records, cursor, range_count, "receiver ranges"
            )
        else:
            values, cursor = _values(records, cursor, "range bounds", 2)
            receiver_ranges = np.linspace(
                values[0], values[1], range_count, dtype=np.float64
            )
    else:
        values, cursor = _values(records, cursor, "range bounds", 2)
        receiver_ranges = np.linspace(
            values[0], values[1], 100, endpoint=False, dtype=np.float64
        )

    return ParsedSnap(
        environment=SnapEnvironment(
            options=options,
            frequencies=np.asarray(frequencies, dtype=np.float64),
            maximum_modes=maximum_modes,
            water_depth=water_depth,
            roughness=roughness,
            attenuation=attenuation,
            water_heights=np.asarray(water_heights, dtype=np.float64),
            water_speeds=np.asarray(water_speeds, dtype=np.float64),
            sediment_thickness=sediment_thickness,
            sediment_density=sediment_density,
            sediment_heights=np.asarray(sediment_heights, dtype=np.float64),
            sediment_speeds=np.asarray(sediment_speeds, dtype=np.float64),
            bottom_density=bottom_density,
            bottom_compressional_speed=bottom_compressional_speed,
            bottom_shear_speed=bottom_shear_speed,
            source_depths=source_depths,
            receiver_depths=receiver_depths,
            receiver_ranges=receiver_ranges,
            array_tilt=array_tilt,
            receiver_range_offsets=range_offsets,
            receiver_time_offsets=time_offsets,
            array_x=array_x,
            array_y=array_y,
            array_shape=array_shape,
            multiple_geometry=multiple_geometry,
            grain_size=grain_size,
            source_factors=np.zeros(
                np.asarray(frequencies).size, dtype=np.float64
            ),
            source_spectrum=np.zeros((0, 0), dtype=np.complex128),
            time_delay=0.0,
            error_variance=None,
            eof_coefficients=np.zeros(0, dtype=np.float64),
        ),
        next_record=cursor,
    )
