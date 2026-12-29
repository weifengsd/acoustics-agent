"""TPEM environment parsing and refractivity-profile numerical primitives."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.parameters import ParameterSpace
from .base import ForwardModelRejected


@dataclass(frozen=True)
class TpemOptions:
    source: str
    user_steps: bool = False
    seof_generation: bool = False
    magnitude: bool = False
    clutter_power: bool = False
    parametric_profile: bool = False
    range_polynomial: bool = False
    multiple_beams: bool = False
    maximum_deficit_constraint: bool = False
    meteorological_constraint: bool = False


def parse_tpem_options(text: str) -> TpemOptions:
    """Decode the model-local option line handled by ``tpemoption``."""

    source = text.split("!", 1)[0].strip()
    return TpemOptions(
        source=source,
        user_steps="u" in source,
        seof_generation="E" in source,
        magnitude="m" in source,
        clutter_power="c" in source,
        parametric_profile="p" in source,
        range_polynomial="a" in source,
        multiple_beams="d" in source,
        maximum_deficit_constraint="r" in source,
        meteorological_constraint="e" in source,
    )


@dataclass
class TpemExplicitProfile:
    start_range: float
    heights: npt.NDArray[np.float64]
    refractivity: npt.NDArray[np.float64]


@dataclass
class TpemParametricProfile:
    start_range: float
    base_height: float
    thickness: float
    offset: float
    deficit: float
    maximum_height: float
    coefficients: npt.NDArray[np.float64]


@dataclass
class TpemEnvironment:
    options: TpemOptions
    frequencies: npt.NDArray[np.float64]
    field_type: int
    antenna_height: float
    antenna_pattern: int
    beam_width: float
    elevation: float
    beam_elevations: npt.NDArray[np.float64]
    minimum_height: float
    maximum_height: float
    height_count: int
    minimum_range: float
    maximum_range: float
    range_count: int
    output_height_step: float
    output_range_step: float
    propagation_range_step: float | None
    propagation_height_step: float | None
    fft_power: int | None
    capping_coefficients: npt.NDArray[np.float64]
    explicit_profiles: list[TpemExplicitProfile]
    parametric_profiles: list[TpemParametricProfile]
    polynomial_factors: npt.NDArray[np.float64]
    polynomial_basis: npt.NDArray[np.float64]
    terrain_ranges: npt.NDArray[np.float64]
    terrain_heights: npt.NDArray[np.float64]
    noise_floor: float | None
    clutter_edges: npt.NDArray[np.float64]
    clutter_cross_sections: npt.NDArray[np.float64]
    clutter_reference_mean: float | None
    eof_coefficients: npt.NDArray[np.float64]
    eof_basis: EofBasis | None = None

    @property
    def receiver_ranges(self) -> npt.NDArray[np.float64]:
        return self.minimum_range + self.output_range_step * np.arange(
            self.range_count
        )

    @property
    def receiver_heights(self) -> npt.NDArray[np.float64]:
        if self.height_count == 1:
            return np.asarray([self.minimum_height], dtype=np.float64)
        return np.linspace(
            self.minimum_height,
            self.maximum_height,
            self.height_count,
            dtype=np.float64,
        )

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "TpemEnvironment":
        updated = deepcopy(self)
        updated.eof_basis = basis
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("TPEM EOF amplitude count does not match the basis")
        updated.eof_coefficients = values.copy()
        return updated

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "TpemEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, value in zip(space.parameters, values):
            if spec.physical_index == 11:
                index = spec.layer_index - 1
                if not 0 <= index < len(updated.eof_coefficients):
                    raise IndexError("TPEM EOF coefficient is outside the model")
                updated.eof_coefficients[index] = float(value)
            else:
                updated._assign_physical(
                    spec.physical_index,
                    spec.layer_index,
                    spec.third_index,
                    float(value),
                )
        if updated.eof_basis is not None:
            generated = updated.eof_basis.evaluate(updated.eof_coefficients)
            for target, value in zip(updated.eof_basis.targets, generated):
                updated._assign_physical(
                    target.physical_index,
                    target.layer_index,
                    target.third_index,
                    float(value),
                )
        return updated

    def _assign_physical(
        self,
        physical: int,
        layer_index: int,
        third_index: int | None,
        value: float,
    ) -> None:
        layer = layer_index - 1
        profile = 0 if third_index is None else third_index - 1
        if physical in {1, 2}:
            if not 0 <= profile < len(self.explicit_profiles):
                raise IndexError("TPEM refractivity profile is outside the model")
            target = self.explicit_profiles[profile]
            array = target.refractivity if physical == 1 else target.heights
            if not 0 <= layer < len(array):
                raise IndexError("TPEM refractivity point is outside the model")
            array[layer] = value
        elif physical in {3, 4}:
            array = self.terrain_ranges if physical == 3 else self.terrain_heights
            if not 0 <= layer < len(array):
                raise IndexError("TPEM terrain point is outside the model")
            array[layer] = value
        elif physical in {5, 9}:
            self.maximum_range = value
        elif physical == 6:
            self.antenna_height = value
        elif physical == 7:
            if not 0 <= layer < len(self.capping_coefficients):
                raise IndexError("TPEM capping coefficient is outside the model")
            self.capping_coefficients[layer] = value
        elif physical in {12, 13, 14, 15}:
            if not 0 <= layer < len(self.parametric_profiles):
                raise IndexError("TPEM parametric profile is outside the model")
            target = self.parametric_profiles[layer]
            attribute = {
                12: "base_height",
                13: "thickness",
                14: "offset",
                15: "deficit",
            }[physical]
            setattr(target, attribute, value)
        elif physical == 16:
            self.noise_floor = value
        elif physical == 17:
            if not 0 <= profile < len(self.parametric_profiles):
                raise IndexError("TPEM parametric profile is outside the model")
            coefficients = self.parametric_profiles[profile].coefficients
            if not 0 <= layer < len(coefficients):
                raise IndexError("TPEM profile coefficient is outside the model")
            coefficients[layer] = value
        elif physical == 18:
            if not 0 <= layer < len(self.clutter_cross_sections):
                raise IndexError("TPEM clutter node is outside the model")
            self.clutter_cross_sections[layer] = value
        elif physical == 19:
            column = 0 if third_index is None else third_index - 1
            if (
                not 0 <= layer < self.polynomial_factors.shape[0]
                or not 0 <= column < self.polynomial_factors.shape[1]
            ):
                raise IndexError("TPEM polynomial factor is outside the model")
            self.polynomial_factors[layer, column] = value
        else:
            raise ValueError(f"unsupported TPEM physical parameter {physical}")


@dataclass(frozen=True)
class ParsedTpem:
    environment: TpemEnvironment
    next_record: int


@dataclass(frozen=True)
class TpemGeneratedProfile:
    heights: npt.NDArray[np.float64]
    phase_refractivity: npt.NDArray[np.float64]
    adjusted_minimum: float
    source_excess: float
    effective_base_height: float
    effective_thickness: float
    valid: bool


@dataclass(frozen=True)
class TpemPropagationFactors:
    """Precomputed factors for one split-step Fourier PE grid."""

    wavelength: float
    wavenumber: float
    height_step: float
    range_step: float
    grid_intervals: int
    maximum_height: float
    filter: npt.NDArray[np.float64]
    free_space: npt.NDArray[np.complex128]


class TpemForwardModel:
    """Split-step PE forward model for field, loss, and clutter TPEM cases."""

    name = "tpem"

    def __init__(
        self, environment: TpemEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters
        self._initialized = False

    def initialize(self) -> None:
        self._initialized = True

    def predict(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        if not self._initialized:
            self.initialize()
        try:
            environment = self.environment.with_parameters(
                self.parameters, parameters
            )
            if environment.field_type not in {0, 1}:
                raise ValueError(f"unsupported TPEM field type {environment.field_type}")
            profile_count = len(environment.explicit_profiles) + len(
                environment.parametric_profiles
            )
            if profile_count < 1:
                raise ValueError("TPEM requires at least one refractivity profile")

            output = np.empty(
                (
                    environment.frequencies.size,
                    environment.height_count,
                    environment.range_count,
                ),
                dtype=np.complex128,
            )
            for frequency_index, frequency in enumerate(environment.frequencies):
                elevation = (
                    environment.beam_elevations[frequency_index]
                    if environment.options.multiple_beams
                    else environment.elevation
                )
                output[frequency_index] = _predict_tpem_frequency(
                    environment,
                    float(frequency),
                    elevation=float(elevation),
                )
            if environment.options.clutter_power:
                output = apply_tpem_clutter_power(output, environment)
        except (ValueError, RuntimeError) as error:
            raise ForwardModelRejected(str(error)) from error
        if not np.all(np.isfinite(output)):
            raise ForwardModelRejected("TPEM produced a non-finite field")
        return output


def _tpem_output_ranges(
    environment: TpemEnvironment,
) -> npt.NDArray[np.float64]:
    if environment.range_count == 1:
        return np.asarray([environment.maximum_range], dtype=np.float64)
    return np.linspace(
        environment.minimum_range,
        environment.maximum_range,
        environment.range_count,
        dtype=np.float64,
    )


def _select_tpem_propagation_grid(
    environment: TpemEnvironment, frequency_mhz: float
) -> TpemPropagationFactors:
    wavelength = 299.79245 / frequency_mhz
    if environment.options.user_steps:
        if (
            environment.propagation_height_step is None
            or environment.propagation_range_step is None
            or environment.fft_power is None
        ):
            raise ValueError("TPEM user PE sampling requires height, range, and FFT settings")
        height_step = environment.propagation_height_step
        range_step = environment.propagation_range_step
        grid_intervals = 2**environment.fft_power
    else:
        angle = 7.0 * 1.74533e-2
        height_step = 0.5 * wavelength / np.sin(angle)
        divisor = int(environment.output_height_step / height_step) + 1
        height_step = environment.output_height_step / divisor
        grid_intervals = (
            1024 if environment.terrain_ranges.size else 512
        )
        profile_heights = [
            float(profile.heights[-1])
            for profile in environment.explicit_profiles
        ] + [
            float(profile.maximum_height)
            for profile in environment.parametric_profiles
        ]
        height_limit = max(
            [environment.maximum_height, environment.antenna_height]
            + profile_heights
        )
        while 0.75 * grid_intervals * height_step < height_limit:
            grid_intervals *= 2
            if grid_intervals > 4096:
                raise ValueError("TPEM PE grid exceeds the legacy FFT limit")
        if (
            environment.terrain_ranges.size
            and 0.74 * grid_intervals * height_step > height_limit
        ):
            # PESTEP first selects the terrain FFT size with GETFFTSZ, then
            # maximizes the propagation angle within that same transform.
            # Keeping this order matters: tpem_rd remains a 1024-point grid
            # while DELZ is reduced from 1.0 m to 0.5 m.
            target_maximum_height = height_limit / 0.74
            sine_angle = min(
                grid_intervals
                * wavelength
                * 0.5
                / target_maximum_height,
                0.9,
            )
            terrain_height_step = wavelength * 0.5 / sine_angle
            divisor = (
                int(
                    environment.output_height_step
                    / terrain_height_step
                )
                + 1
            )
            terrain_height_step = (
                environment.output_height_step / divisor
            )
            while terrain_height_step < wavelength * 0.5:
                divisor -= 1
                terrain_height_step = (
                    environment.output_height_step / divisor
                )
            height_step = terrain_height_step
        wavenumber = 2.0 * np.pi / wavelength
        range_step = min(2.0 * wavenumber * height_step**2, 700.0)
        range_step = min(
            range_step,
            (50.0 if environment.terrain_ranges.size else 400.0)
            * wavelength,
        )

    height_divisor = int(
        environment.output_height_step / height_step + 0.99
    )
    if height_divisor < 1:
        raise ValueError("TPEM PE height step exceeds the output spacing")
    height_step = environment.output_height_step / height_divisor
    output_ranges = _tpem_output_ranges(environment)
    range_interval = (
        output_ranges[0]
        if output_ranges.size == 1
        else output_ranges[1] - output_ranges[0]
    )
    range_divisor = int(range_interval / range_step + 0.99)
    if range_divisor < 1:
        raise ValueError("TPEM PE range step exceeds the output spacing")
    range_step = range_interval / range_divisor
    return build_propagation_factors(
        frequency_mhz=frequency_mhz,
        height_step=height_step,
        range_step=range_step,
        grid_intervals=grid_intervals,
    )


def _tpem_phase_profile(
    environment: TpemEnvironment,
    factors: TpemPropagationFactors,
    *,
    profile_range: float = 0.0,
    ground_height: float = 0.0,
) -> npt.NDArray[np.float64]:
    phase_scale = 1.0e-6 * factors.wavenumber
    if environment.parametric_profiles:
        profiles = environment.parametric_profiles
        ranges = np.asarray(
            [profile.start_range for profile in profiles], dtype=np.float64
        )
        if len(profiles) == 1 or profile_range >= ranges[-1]:
            profile = deepcopy(profiles[-1])
        else:
            upper = max(1, int(np.searchsorted(ranges, profile_range)))
            lower = upper - 1
            fraction = (profile_range - ranges[lower]) / (
                ranges[upper] - ranges[lower]
            )
            first = profiles[lower]
            second = profiles[upper]
            profile = TpemParametricProfile(
                start_range=profile_range,
                base_height=first.base_height
                + fraction * (second.base_height - first.base_height),
                thickness=first.thickness
                + fraction * (second.thickness - first.thickness),
                offset=first.offset + fraction * (second.offset - first.offset),
                deficit=first.deficit
                + fraction * (second.deficit - first.deficit),
                maximum_height=first.maximum_height
                + fraction
                * (second.maximum_height - first.maximum_height),
                coefficients=first.coefficients
                + fraction * (second.coefficients - first.coefficients),
            )
        if environment.options.range_polynomial:
            if environment.polynomial_basis.size == 0:
                raise ValueError(
                    "TPEM range-polynomial propagation requires markov.in"
                )
            basis = interpolate_tpem_polynomial_basis(
                environment.polynomial_basis,
                profile_range,
                environment.maximum_range,
            )
            coefficients = environment.polynomial_factors[:, 0]
            if coefficients.size > basis.size:
                raise ValueError(
                    "TPEM polynomial factor count exceeds the Markov basis"
                )
            profile.base_height = max(
                0.0, float(np.dot(coefficients, basis[: coefficients.size]))
            )
        generated = generate_parametric_profile(
            base_height=profile.base_height - ground_height,
            thickness=profile.thickness,
            offset=profile.offset,
            deficit=profile.deficit,
            coefficients=profile.coefficients,
            source_height=environment.antenna_height,
            depth_step=factors.height_step,
            grid_intervals=factors.grid_intervals,
            phase_scale=phase_scale,
            maximum_deficit_constraint=(
                environment.options.maximum_deficit_constraint
            ),
            meteorological_constraint=(
                environment.options.meteorological_constraint
            ),
        )
        if not generated.valid:
            raise ValueError("TPEM parametric profile violates its constraints")
        return generated.phase_refractivity

    profiles = environment.explicit_profiles
    ranges = np.asarray(
        [profile.start_range for profile in profiles], dtype=np.float64
    )
    if len(profiles) == 1 or profile_range >= ranges[-1]:
        heights = profiles[-1].heights.copy()
        refractivity = profiles[-1].refractivity.copy()
    else:
        upper = max(1, int(np.searchsorted(ranges, profile_range)))
        lower = upper - 1
        fraction = (profile_range - ranges[lower]) / (
            ranges[upper] - ranges[lower]
        )
        heights = profiles[lower].heights + fraction * (
            profiles[upper].heights - profiles[lower].heights
        )
        refractivity = profiles[lower].refractivity + fraction * (
            profiles[upper].refractivity
            - profiles[lower].refractivity
        )
        keep = np.ones(heights.size, dtype=bool)
        keep[:-1] = np.abs(np.diff(heights)) > 1.0e-3
        heights = heights[keep]
        refractivity = refractivity[keep]
    gradient = (
        refractivity[-1] - refractivity[-2]
    ) / (heights[-1] - heights[-2])
    if gradient < 0:
        raise ValueError("TPEM final refractivity gradient is negative")
    extension_height = max(
        1.0e4,
        factors.maximum_height + factors.height_step,
    )
    refractivity = np.append(
        refractivity,
        refractivity[-1] + (extension_height - heights[-1]) * gradient,
    )
    heights = np.append(heights, extension_height) - ground_height
    return interpolate_refractivity_profile(
        heights,
        refractivity,
        height_step=factors.height_step,
        grid_intervals=factors.grid_intervals,
        phase_scale=phase_scale,
    )


def _predict_tpem_frequency(
    environment: TpemEnvironment,
    frequency_mhz: float,
    *,
    elevation: float,
) -> npt.NDArray[np.complex128]:
    factors = _select_tpem_propagation_grid(environment, frequency_mhz)
    range_dependent = (
        len(environment.explicit_profiles)
        + len(environment.parametric_profiles)
        > 1
        or environment.options.range_polynomial
    )
    terrain = environment.terrain_ranges.size > 0
    phase = None
    if not range_dependent and not terrain:
        phase = environmental_phase(
            _tpem_phase_profile(environment, factors), factors
        )
    field = initialize_tpem_field(
        factors,
        antenna_height=environment.antenna_height,
        antenna_pattern=environment.antenna_pattern,
        beam_width=environment.beam_width,
        elevation=elevation,
    )
    ranges = _tpem_output_ranges(environment)
    response = np.empty(
        (environment.height_count, environment.range_count),
        dtype=np.complex128,
    )
    receiver_indices = np.floor(
        environment.receiver_heights / factors.height_step + 0.5
    ).astype(int)
    if np.any(receiver_indices > factors.grid_intervals):
        raise ValueError("TPEM receiver height is outside the PE grid")
    step = 0
    current_range = 0.0
    current_ground = (
        float(environment.terrain_heights[0]) if terrain else 0.0
    )
    current_ground_index = int(
        np.floor(current_ground / factors.height_step + 0.5)
    )
    for range_index, target_range in enumerate(ranges):
        while current_range < target_range - 0.1 * factors.range_step:
            midpoint_range = current_range + 0.5 * factors.range_step
            next_range = current_range + factors.range_step
            current_ground, slope = _tpem_terrain_height_and_slope(
                environment, next_range
            )
            midpoint_ground, _ = _tpem_terrain_height_and_slope(
                environment, midpoint_range
            )
            next_ground_index = int(
                np.floor(current_ground / factors.height_step + 0.5)
            )
            bins = abs(next_ground_index - current_ground_index)
            if terrain and slope < 0.0 and bins:
                field = shift_tpem_field(
                    field, bins, rising_terrain=False
                )
            if phase is None:
                step_phase = environmental_phase(
                    _tpem_phase_profile(
                        environment,
                        factors,
                        profile_range=midpoint_range,
                        ground_height=midpoint_ground,
                    ),
                    factors,
                )
            else:
                step_phase = phase
            field = propagate_tpem_step(field, factors, step_phase)
            if terrain and slope >= 0.0 and bins:
                field = shift_tpem_field(field, bins, rising_terrain=True)
            step += 1
            current_range = factors.range_step * step
            current_ground_index = next_ground_index
        if not np.isclose(
            current_range,
            target_range,
            rtol=0.0,
            atol=0.01 * factors.range_step,
        ):
            raise ValueError(
                "TPEM complex-field output is not aligned to the PE range grid"
            )
        local_indices = receiver_indices - current_ground_index
        # TPEMINIT's IZG/JSTART convention excludes the output point at the
        # terrain boundary as well as points strictly below it.
        below_ground = (
            environment.receiver_heights <= current_ground
            if terrain
            else local_indices < 0
        )
        local_indices = np.clip(
            local_indices, 0, factors.grid_intervals
        )
        complex_field = field[local_indices] / (
            2.0 * factors.wavenumber * np.sqrt(current_range)
        )
        if environment.field_type == 1:
            response[:, range_index] = complex_field
        else:
            amplitude = np.maximum(np.abs(field[local_indices]), 1.0e-13)
            propagation_loss = (
                -20.0 * np.log10(amplitude)
                + 10.0 * np.log10(current_range)
                + 20.0 * np.log10(2.0 * factors.wavenumber)
            )
            centibels = np.trunc(10.0 * propagation_loss).astype(np.int64)
            response[:, range_index] = -0.1 * centibels
        response[below_ground, range_index] = 0.0
        if terrain:
            # TPEMINIT copies C_FIELD(JSTART:) into RESP(1:) and leaves the
            # tail empty. Preserve that observable packing convention even
            # though the returned height labels remain the original grid.
            skipped = int(np.count_nonzero(below_ground))
            if skipped:
                packed = response[:, range_index].copy()
                response[:, range_index] = 0.0
                response[: environment.height_count - skipped, range_index] = (
                    packed[skipped:]
                )
    return response


def parse_tpem_polynomial_basis(
    text: str,
) -> npt.NDArray[np.float64]:
    """Read the legacy ``markov.in`` range-polynomial basis."""

    rows: list[list[float]] = []
    width: int | None = None
    for record in text.splitlines():
        if not record.strip() or record.lstrip().startswith("!"):
            continue
        values = numeric_fields(record)
        if len(values) < 2:
            raise LegacyInputError(
                "TPEM markov.in rows require an index and basis values"
            )
        # rdpara replaces the file's row-coordinate column with a constant.
        row = [1.0, *values[1:]]
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise LegacyInputError(
                "TPEM markov.in rows have inconsistent widths"
            )
        rows.append(row)
    if len(rows) < 2:
        raise LegacyInputError("TPEM markov.in requires at least two rows")
    return np.asarray(rows, dtype=np.float64)


def interpolate_tpem_polynomial_basis(
    basis: npt.ArrayLike,
    range_value: float,
    maximum_range: float,
) -> npt.NDArray[np.float64]:
    """Interpolate ``rdpara`` basis rows at one propagation range."""

    values = np.asarray(basis, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("TPEM polynomial basis must be a two-dimensional table")
    if maximum_range <= 0:
        raise ValueError("TPEM maximum range must be positive")
    position = (
        np.clip(float(range_value), 0.0, float(maximum_range))
        / float(maximum_range)
        * (values.shape[0] - 1)
    )
    lower = min(int(position), values.shape[0] - 2)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[lower + 1] * fraction


def _tpem_clutter_cross_section(
    ranges: npt.ArrayLike,
    edges: npt.ArrayLike,
    cross_sections: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Interpolate the triangular clutter nodes used by ``addclutterpower``."""

    output_ranges = np.asarray(ranges, dtype=np.float64)
    nodes = np.asarray(edges, dtype=np.float64)
    values = np.asarray(cross_sections, dtype=np.float64)
    if nodes.shape != (values.size + 2,):
        raise ValueError("TPEM clutter edges must contain node count plus two")
    if np.any(np.diff(nodes) <= 0):
        raise ValueError("TPEM clutter edges must be strictly increasing")
    result = np.zeros_like(output_ranges)
    for index, value in enumerate(values):
        left, center, right = nodes[index : index + 3]
        left_side = (output_ranges > left) & (output_ranges < center)
        right_side = (output_ranges >= center) & (output_ranges < right)
        result[left_side] += value * (
            (output_ranges[left_side] - left) / (center - left)
        )
        result[right_side] += value * (
            (right - output_ranges[right_side]) / (right - center)
        )
    return result


def _truncate_tpem_clutter(
    values: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Apply the zero-floor redistribution loop from ``forw2``."""

    result = np.asarray(values, dtype=np.float64).copy()
    order = np.argsort(result)
    shift = 0.0
    first_positive = result.size
    for position, index in enumerate(order):
        if result[index] - shift >= 0.0:
            first_positive = position
            break
        denominator = result.size - position - 1
        if denominator < 1:
            result[index] = 0.0
            return result
        shift = -(result[index] - shift) / denominator + shift
        result[index] = 0.0
    result[order[first_positive:]] -= shift
    return result


def apply_tpem_clutter_power(
    response: npt.ArrayLike,
    environment: TpemEnvironment,
) -> npt.NDArray[np.complex128]:
    """Convert TPEM field/loss output to the legacy clutter-power response."""

    values = np.asarray(response, dtype=np.complex128)
    expected = (
        environment.frequencies.size,
        environment.height_count,
        environment.range_count,
    )
    if values.shape != expected:
        raise ValueError(f"TPEM clutter response must have shape {expected}")
    if environment.height_count != 1:
        raise ValueError("TPEM clutter power supports exactly one output height")
    ranges = _tpem_output_ranges(environment)
    range_gain = 10.0 * np.log10(ranges / 1000.0)
    if environment.field_type == 0:
        clutter = 2.0 * values.real[:, 0, :] + range_gain
    else:
        amplitude = np.maximum(np.abs(values[:, 0, :]), 1.0e-30)
        clutter = 40.0 * np.log10(amplitude) + range_gain
    clutter += _tpem_clutter_cross_section(
        ranges,
        environment.clutter_edges,
        environment.clutter_cross_sections,
    )[None, :]
    if environment.noise_floor is not None:
        clutter = np.maximum(clutter, environment.noise_floor)

    target_mean = (
        100.0
        if environment.clutter_reference_mean is None
        else float(environment.clutter_reference_mean)
    )
    clutter += target_mean - float(np.mean(clutter))
    clutter = _truncate_tpem_clutter(clutter.reshape(-1)).reshape(
        clutter.shape
    )
    return clutter[:, None, :].astype(np.complex128)


def _tpem_terrain_height_and_slope(
    environment: TpemEnvironment, range_value: float
) -> tuple[float, float]:
    if not environment.terrain_ranges.size:
        return 0.0, 0.0
    ranges = environment.terrain_ranges
    heights = environment.terrain_heights
    if ranges.size != heights.size or ranges.size < 2:
        raise ValueError("TPEM terrain requires at least two paired points")
    if ranges[0] > 0 or np.any(np.diff(ranges) <= 0):
        raise ValueError("TPEM terrain ranges must increase from zero")
    if range_value > ranges[-1]:
        raise ValueError("TPEM terrain ends before the requested output range")
    segment = min(
        int(np.searchsorted(ranges, range_value, side="right")) - 1,
        ranges.size - 2,
    )
    segment = max(segment, 0)
    slope = (heights[segment + 1] - heights[segment]) / (
        ranges[segment + 1] - ranges[segment]
    )
    height = heights[segment] + slope * (
        range_value - ranges[segment]
    )
    return float(max(height, 0.0)), float(slope)


def legacy_sine_transform(values: npt.ArrayLike) -> npt.NDArray:
    """Apply the unnormalised TPEM ``SINFFT`` transform.

    The legacy routine is a negative DST-I on the interior points and leaves
    the two Dirichlet boundary values untouched.  Its square is ``N/2`` times
    the identity, so TPEM places the inverse scale ``2/N`` in ``PHASE1``.
    """

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("TPEM sine transform requires a one-dimensional array")
    intervals = array.size - 1
    if intervals < 2 or intervals & (intervals - 1):
        raise ValueError("TPEM sine-transform intervals must be a power of two")
    if np.iscomplexobj(array):
        return legacy_sine_transform(array.real) + 1j * legacy_sine_transform(
            array.imag
        )
    interior = np.asarray(array[1:intervals], dtype=np.float64)
    extension = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            interior,
            np.zeros(1, dtype=np.float64),
            -interior[::-1],
        )
    )
    transformed = np.asarray(array, dtype=np.float64).copy()
    transformed[1:intervals] = np.fft.fft(extension).imag[1:intervals] / 2.0
    return transformed


def tpem_tail_filter(grid_intervals: int) -> npt.NDArray[np.float64]:
    """Return the cosine taper applied to the upper quarter of a TPEM grid."""

    if grid_intervals < 4 or grid_intervals % 4:
        raise ValueError("TPEM grid intervals must be divisible by four")
    taper = np.ones(grid_intervals + 1, dtype=np.float64)
    start = 3 * (grid_intervals // 4)
    index = np.arange(grid_intervals - start + 1, dtype=np.float64)
    taper[start:] = 0.5 + 0.5 * np.cos(
        4.0 * np.pi * index / grid_intervals
    )
    return taper


def build_propagation_factors(
    *,
    frequency_mhz: float,
    height_step: float,
    range_step: float,
    grid_intervals: int,
) -> TpemPropagationFactors:
    """Port the deterministic ``PHASE1`` grid and propagator calculations."""

    if frequency_mhz <= 0 or height_step <= 0 or range_step <= 0:
        raise ValueError("TPEM frequency and PE steps must be positive")
    if grid_intervals < 4 or grid_intervals & (grid_intervals - 1):
        raise ValueError("TPEM grid intervals must be a power of two")
    wavelength = 299.79245 / float(frequency_mhz)
    wavenumber = 2.0 * np.pi / wavelength
    maximum_height = float(grid_intervals) * float(height_step)
    delta_p = np.pi / maximum_height
    ratio = np.minimum(
        1.0,
        (np.arange(grid_intervals + 1) * delta_p / wavenumber) ** 2,
    )
    angle = range_step * wavenumber * (1.0 - np.sqrt(1.0 - ratio))
    taper = tpem_tail_filter(grid_intervals)
    free_space = (
        np.exp(-1j * angle) * (2.0 / grid_intervals) * taper
    ).astype(np.complex128)
    return TpemPropagationFactors(
        wavelength=wavelength,
        wavenumber=wavenumber,
        height_step=float(height_step),
        range_step=float(range_step),
        grid_intervals=int(grid_intervals),
        maximum_height=maximum_height,
        filter=taper,
        free_space=free_space,
    )


def interpolate_refractivity_profile(
    heights: npt.ArrayLike,
    refractivity: npt.ArrayLike,
    *,
    height_step: float,
    grid_intervals: int,
    phase_scale: float,
) -> npt.NDArray[np.float64]:
    """Linearly interpolate an explicit M-unit profile as ``INTPROF`` does."""

    source_heights = np.asarray(heights, dtype=np.float64)
    source_values = np.asarray(refractivity, dtype=np.float64)
    if (
        source_heights.ndim != 1
        or source_values.shape != source_heights.shape
        or source_heights.size < 2
    ):
        raise ValueError("TPEM profile heights and values must be paired")
    if np.any(np.diff(source_heights) <= 0):
        raise ValueError("TPEM profile heights must be strictly increasing")
    if height_step <= 0 or grid_intervals < 1:
        raise ValueError("TPEM profile grid must be positive")
    grid = np.arange(grid_intervals + 1, dtype=np.float64) * height_step
    slopes = np.diff(source_values) / np.diff(source_heights)
    indices = np.searchsorted(source_heights, grid, side="left")
    indices = np.clip(indices, 1, source_heights.size - 1)
    lower = indices - 1
    interpolated = source_values[lower] + (
        (grid - source_heights[lower]) * slopes[lower]
    )
    return interpolated * float(phase_scale)


def _antenna_factor(
    pattern: int,
    sine_angle: npt.NDArray[np.float64],
    *,
    beam_width: float,
    elevation: float,
) -> npt.NDArray[np.float64]:
    """Vector form of the legacy ``ANTPAT`` patterns used by ``XYINIT``."""

    factor = np.ones_like(sine_angle)
    width = np.deg2rad(np.clip(beam_width, 0.05, 45.0))
    elevation_radians = np.deg2rad(np.clip(elevation, -10.0, 10.0))
    if pattern == 1:
        scale = 0.34657359 / np.sin(0.5 * width) ** 2
        return np.exp(
            -(sine_angle - np.sin(elevation_radians)) ** 2 * scale
        )
    if pattern not in {2, 3, 4}:
        return factor
    angle = np.arcsin(np.clip(sine_angle, -1.0, 1.0))
    difference = angle - elevation_radians
    if pattern == 3:
        sine_width = np.sin(width)
        above = difference > width
        factor[above] = sine_width / np.sin(difference[above])
        below = difference < 0.0
        factor[below] = np.clip(1.0 + difference[below] / width, 0.03, 1.0)
        return factor
    scale = 1.39157 / np.sin(0.5 * width)
    if pattern == 4:
        direct_angle = np.abs(sine_angle)
        special = direct_angle > elevation_radians
        difference[special] = angle[special] - direct_angle[special]
    argument = scale * np.sin(difference)
    active = np.abs(difference) > 1.0e-6
    factor[active] = np.clip(
        np.sin(argument[active]) / argument[active], 0.03, 1.0
    )
    cutoff = np.pi / scale
    maximum = np.arctan(cutoff / np.sqrt(max(1.0 - cutoff**2, 0.0)))
    factor[np.abs(difference) > maximum] = 0.03
    return factor


def initialize_tpem_field(
    factors: TpemPropagationFactors,
    *,
    antenna_height: float,
    antenna_pattern: int = 0,
    beam_width: float = 1.0,
    elevation: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Create and transform the ``XYINIT`` starter field onto the height grid."""

    count = factors.grid_intervals
    sine_angle = (
        np.arange(count + 1, dtype=np.float64)
        * np.pi
        / factors.maximum_height
        / factors.wavenumber
    )
    direct = _antenna_factor(
        antenna_pattern,
        sine_angle,
        beam_width=beam_width,
        elevation=elevation,
    )
    reflected = _antenna_factor(
        antenna_pattern,
        -sine_angle,
        beam_width=beam_width,
        elevation=elevation,
    )
    phase = sine_angle * factors.wavenumber * antenna_height
    scale = np.sqrt(factors.wavelength) / factors.maximum_height
    spectral = scale * (
        direct * np.exp(-1j * phase) - reflected * np.exp(1j * phase)
    )
    spectral[[0, count]] = 0.0
    spectral *= factors.filter
    return legacy_sine_transform(spectral).astype(np.complex128)


def environmental_phase(
    phase_refractivity: npt.ArrayLike,
    factors: TpemPropagationFactors,
) -> npt.NDArray[np.complex128]:
    """Build the filtered z-space environmental term from ``PHASE2``."""

    profile = np.asarray(phase_refractivity, dtype=np.float64)
    expected = (factors.grid_intervals + 1,)
    if profile.shape != expected:
        raise ValueError(f"TPEM phase profile must have shape {expected}")
    return (
        np.exp(1j * factors.range_step * profile) * factors.filter
    ).astype(np.complex128)


def propagate_tpem_step(
    field: npt.ArrayLike,
    factors: TpemPropagationFactors,
    environment: npt.ArrayLike,
) -> npt.NDArray[np.complex128]:
    """Advance one split-step Fourier PE range step."""

    values = np.asarray(field, dtype=np.complex128)
    phase = np.asarray(environment, dtype=np.complex128)
    expected = (factors.grid_intervals + 1,)
    if values.shape != expected or phase.shape != expected:
        raise ValueError(f"TPEM field and phase must have shape {expected}")
    spectrum = legacy_sine_transform(values) * factors.free_space
    return legacy_sine_transform(spectrum) * phase


def shift_tpem_field(
    field: npt.ArrayLike, bins: int, *, rising_terrain: bool
) -> npt.NDArray[np.complex128]:
    """Port ``DOSHIFT`` for a whole-bin terrain-height change."""

    values = np.asarray(field, dtype=np.complex128)
    if values.ndim != 1 or values.size < 3:
        raise ValueError("TPEM terrain shifting requires a field vector")
    if bins < 0 or bins >= values.size - 1:
        raise ValueError("TPEM terrain shift is outside the field grid")
    shifted = values.copy()
    if bins:
        if rising_terrain:
            shifted[1 : values.size - 1 - bins] = values[
                1 + bins : values.size - 1
            ]
            shifted[values.size - 1 - bins : values.size - 1] = 0.0
        else:
            shifted[1 + bins : values.size - 1] = values[
                1 : values.size - 1 - bins
            ]
            shifted[1 : 1 + bins] = 0.0
    shifted[0] = 0.0
    return shifted


def generate_parametric_profile(
    *,
    base_height: float,
    thickness: float,
    offset: float,
    deficit: float,
    coefficients: npt.ArrayLike,
    source_height: float,
    depth_step: float,
    grid_intervals: int,
    phase_scale: float,
    maximum_deficit_constraint: bool = False,
    meteorological_constraint: bool = False,
) -> TpemGeneratedProfile:
    """Port ``refparam.f:paramprofile`` onto an explicit PE height grid."""

    if depth_step <= 0 or grid_intervals < 1:
        raise ValueError("TPEM profile grid must be positive")
    coef = np.asarray(coefficients, dtype=np.float64)
    if coef.shape[0] < 3:
        raise ValueError("TPEM parametric profile requires three coefficients")
    n = int(grid_intervals)
    maximum_height = n * depth_step
    base = float(base_height)
    thick = float(thickness)
    if maximum_height - base - thick < 0:
        if base > maximum_height:
            base = maximum_height
            thick = 0.0
        else:
            thick = maximum_height - base
    if thick <= 0:
        raise ValueError("TPEM inversion-layer thickness became non-positive")

    c0 = 0.13
    c1, c2, delta = map(float, coef[:3])
    denominator = 1.0 - c1 / c0
    ahelp = np.inf if denominator == 0 else 1.0 / denominator
    duct_height = (
        ahelp * delta if 0.0 < ahelp < 2.0 else 2.0 * delta
    )
    duct_height = min(duct_height, base)

    heights = np.zeros(n + 1, dtype=np.float64)
    profile = np.zeros(n + 1, dtype=np.float64)
    iz = int((duct_height + depth_step / 2.0) / depth_step)
    for index in range(iz + 1):
        location = depth_step * (index + 0.01)
        heights[index] = location
        if duct_height != 0.0:
            profile[index] = c0 * (
                heights[index]
                - duct_height
                - delta * np.log(heights[index] / duct_height)
            )
    if iz == 0:
        profile[0] = 0.0
    current_value = profile[iz]
    current_height = heights[iz]

    count = int(
        (
            (base - duct_height + depth_step / 2.0)
            - (current_height - duct_height)
        )
        / depth_step
    )
    for index in range(1, count + 1):
        target = index + iz
        location = current_height - duct_height + depth_step * index
        heights[target] = duct_height + location
        # Preserve the original z(i) indexing in refparam.f.
        profile[target] = c1 * heights[index]
    iz += count
    current_value = profile[iz]
    current_height = heights[iz]

    slope = -float(deficit) / thick
    count = int(
        (
            (thick + depth_step / 2.0)
            - (current_height - base)
        )
        / depth_step
    )
    for index in range(1, count + 1):
        target = index + iz
        location = current_height - base + depth_step * index
        heights[target] = base + location
        profile[target] = current_value + slope * location
    iz += count
    current_value = profile[iz]
    current_height = heights[iz]

    for index in range(1, n - iz + 1):
        target = index + iz
        location = current_height - base - thick + depth_step * index
        heights[target] = base + thick + location
        profile[target] = current_value + c2 * location

    minimum_index = int(np.argmin(profile))
    adjusted_minimum = float(
        profile[minimum_index] - 0.118 * heights[minimum_index]
    )
    source_index = min(n, max(0, int(source_height / depth_step + 1.0)))
    source_excess = float(profile[source_index] - profile[minimum_index])
    valid = not (
        (maximum_deficit_constraint and adjusted_minimum < -60.0)
        or (meteorological_constraint and source_excess > 14.0)
    )
    return TpemGeneratedProfile(
        heights=heights,
        phase_refractivity=(profile + float(offset)) * float(phase_scale),
        adjusted_minimum=adjusted_minimum,
        source_excess=source_excess,
        effective_base_height=base,
        effective_thickness=thick,
        valid=valid,
    )


def _record_values(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"TPEM input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"TPEM {label} requires {minimum} values")
    return values, cursor + 1


def parse_tpem_records(records: Sequence[str]) -> ParsedTpem:
    """Parse model records following the common compatibility header."""

    if not records:
        raise LegacyInputError("TPEM model section is empty")
    cursor = 0
    try:
        numeric_fields(records[0])
        options = parse_tpem_options("")
    except LegacyInputError:
        options = parse_tpem_options(records[0])
        cursor = 1

    values, cursor = _record_values(records, cursor, "frequencies")
    if len(values) >= 3:
        first_frequency, last_frequency = values[:2]
        signed_count = int(values[2])
        count = abs(signed_count)
        if count < 1:
            raise LegacyInputError("TPEM frequency count cannot be zero")
        if signed_count < 0:
            values, cursor = _record_values(
                records, cursor, "individual frequencies", count
            )
            frequencies = np.asarray(values[:count], dtype=np.float64)
        elif count == 1:
            frequencies = np.asarray([first_frequency], dtype=np.float64)
        else:
            frequencies = np.linspace(
                first_frequency, last_frequency, count, dtype=np.float64
            )
    else:
        frequencies = np.asarray([values[0]], dtype=np.float64)

    propagation_range_step = propagation_height_step = None
    fft_power = None
    if options.user_steps:
        values, cursor = _record_values(records, cursor, "PE sampling", 3)
        propagation_range_step, propagation_height_step = values[:2]
        fft_power = int(values[2])

    capping = np.zeros(0, dtype=np.float64)
    if options.seof_generation:
        values, cursor = _record_values(records, cursor, "SEOF count")
        count = int(values[0])
        values, cursor = _record_values(
            records, cursor, "SEOF coefficients", count + 1
        )
        capping = np.asarray(values[: count + 1], dtype=np.float64)

    values, cursor = _record_values(records, cursor, "field type")
    field_type = int(values[0])
    values, cursor = _record_values(records, cursor, "antenna height")
    antenna_height = values[0]
    values, cursor = _record_values(records, cursor, "antenna pattern")
    antenna_pattern = int(values[0])
    values, cursor = _record_values(records, cursor, "beam width")
    beam_width = values[0]
    beam_elevations = np.zeros(0, dtype=np.float64)
    if options.multiple_beams:
        values, cursor = _record_values(records, cursor, "beam count")
        beam_count = int(values[0])
        values, cursor = _record_values(
            records, cursor, "beam elevations", beam_count
        )
        beam_elevations = np.asarray(values[:beam_count], dtype=np.float64)
        elevation = float(beam_elevations[0])
        frequencies = np.full(beam_count, frequencies[0], dtype=np.float64)
    else:
        values, cursor = _record_values(records, cursor, "beam elevation")
        elevation = values[0]

    values, cursor = _record_values(records, cursor, "height interval")
    minimum_height, maximum_height = (
        (values[0], values[1]) if len(values) >= 2 else (0.0, values[0])
    )
    values, cursor = _record_values(records, cursor, "range interval")
    minimum_range, maximum_range = (
        (values[0], values[1]) if len(values) >= 2 else (0.0, values[0])
    )
    values, cursor = _record_values(records, cursor, "output grid", 2)
    range_count, height_count = map(int, values[:2])
    if range_count < 1 or height_count < 1:
        raise LegacyInputError("TPEM output counts must be positive")

    if minimum_range <= 0:
        output_range_step = (
            maximum_range - minimum_range
        ) / range_count
        minimum_range = output_range_step
    if range_count != 1:
        output_range_step = (
            maximum_range - minimum_range
        ) / (range_count - 1)
    else:
        output_range_step = maximum_range
    minimum_range = output_range_step * int(
        minimum_range / output_range_step + 0.99
    )
    minimum_range = max(output_range_step, minimum_range)
    maximum_range = minimum_range + output_range_step * (range_count - 1)

    if minimum_height <= 0:
        output_height_step = (
            maximum_height - minimum_height
        ) / height_count
        minimum_height = output_height_step
    else:
        output_height_step = (
            (maximum_height - minimum_height) / (height_count - 1)
            if height_count != 1
            else maximum_height
        )
        minimum_height = max(
            output_height_step,
            minimum_height
            / (int(output_height_step / minimum_height) + 1),
        )

    noise_floor = None
    clutter_edges = np.zeros(0, dtype=np.float64)
    clutter_cross_sections = np.zeros(0, dtype=np.float64)
    if options.clutter_power:
        values, cursor = _record_values(records, cursor, "noise floor")
        noise_floor = values[0]
        values, cursor = _record_values(records, cursor, "clutter count")
        clutter_count = int(values[0])
        values, cursor = _record_values(
            records, cursor, "clutter edges", clutter_count + 2
        )
        clutter_edges = np.asarray(
            values[: clutter_count + 2], dtype=np.float64
        )
        values, cursor = _record_values(
            records, cursor, "clutter cross sections", clutter_count
        )
        clutter_cross_sections = np.asarray(
            values[:clutter_count], dtype=np.float64
        )

    values, cursor = _record_values(records, cursor, "profile dimensions", 2)
    profile_count, level_count = map(int, values[:2])
    explicit_profiles: list[TpemExplicitProfile] = []
    parametric_profiles: list[TpemParametricProfile] = []
    polynomial_factors = np.zeros((0, 1), dtype=np.float64)
    if options.parametric_profile:
        for _ in range(profile_count):
            values, cursor = _record_values(records, cursor, "profile range")
            start_range = values[0]
            values, cursor = _record_values(
                records, cursor, "parametric profile", 5
            )
            values2, cursor = _record_values(
                records, cursor, "profile coefficients", 4
            )
            parametric_profiles.append(
                TpemParametricProfile(
                    start_range=start_range,
                    base_height=values[0],
                    thickness=values[1],
                    offset=values[2],
                    deficit=values[3],
                    maximum_height=values[4],
                    coefficients=np.asarray(values2[:4], dtype=np.float64),
                )
            )
        if options.range_polynomial:
            values, cursor = _record_values(records, cursor, "polynomial count")
            polynomial_count = int(values[0])
            values, cursor = _record_values(
                records, cursor, "polynomial factors", polynomial_count
            )
            polynomial_factors = np.asarray(
                values[:polynomial_count], dtype=np.float64
            )[:, None]
    else:
        for _ in range(profile_count):
            values, cursor = _record_values(records, cursor, "profile range")
            start_range = values[0]
            heights = np.empty(level_count, dtype=np.float64)
            refractivity = np.empty(level_count, dtype=np.float64)
            for level in range(level_count):
                values, cursor = _record_values(
                    records, cursor, "refractivity point", 2
                )
                heights[level], refractivity[level] = values[:2]
            explicit_profiles.append(
                TpemExplicitProfile(
                    start_range=start_range,
                    heights=heights,
                    refractivity=refractivity,
                )
            )

    values, cursor = _record_values(records, cursor, "terrain count")
    terrain_count = int(values[0])
    terrain_ranges = np.empty(terrain_count, dtype=np.float64)
    terrain_heights = np.empty(terrain_count, dtype=np.float64)
    for point in range(terrain_count):
        values, cursor = _record_values(records, cursor, "terrain point", 2)
        terrain_ranges[point], terrain_heights[point] = values[:2]

    return ParsedTpem(
        environment=TpemEnvironment(
            options=options,
            frequencies=frequencies,
            field_type=field_type,
            antenna_height=antenna_height,
            antenna_pattern=antenna_pattern,
            beam_width=beam_width,
            elevation=elevation,
            beam_elevations=beam_elevations,
            minimum_height=minimum_height,
            maximum_height=maximum_height,
            height_count=height_count,
            minimum_range=minimum_range,
            maximum_range=maximum_range,
            range_count=range_count,
            output_height_step=output_height_step,
            output_range_step=output_range_step,
            propagation_range_step=propagation_range_step,
            propagation_height_step=propagation_height_step,
            fft_power=fft_power,
            capping_coefficients=capping,
            explicit_profiles=explicit_profiles,
            parametric_profiles=parametric_profiles,
            polynomial_factors=polynomial_factors,
            polynomial_basis=np.zeros((0, 0), dtype=np.float64),
            terrain_ranges=terrain_ranges,
            terrain_heights=terrain_heights,
            noise_floor=noise_floor,
            clutter_edges=clutter_edges,
            clutter_cross_sections=clutter_cross_sections,
            clutter_reference_mean=None,
            eof_coefficients=np.zeros(0, dtype=np.float64),
        ),
        next_record=cursor,
    )
