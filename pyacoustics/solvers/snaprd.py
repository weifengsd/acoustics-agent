"""Range-dependent SNAP (SNAPRD) environment parsing and state."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.options import LegacyOptions
from .legacy.parameters import ParameterSpace
from .base import ForwardModelRejected
from .snap import (
    SnapEnvironment,
    SnapModes,
    SnapOptions,
    parse_snap_options,
    snap_out_of_plane_geometry,
    solve_snap_modes,
)


@dataclass
class SnapRdSector:
    length: float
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
    # SNAPRD inputs normally use a constant sediment density, but GAMA's
    # profile records can provide a value for every sediment knot.  Preserve
    # those optional profiles when it delegates its range-dependent field to
    # the shared SNAPRD propagator.
    sediment_profile_densities: npt.NDArray[np.float64] | None = None
    sediment_profile_attenuations: npt.NDArray[np.float64] | None = None


@dataclass
class SnapRdEnvironment:
    options: SnapOptions
    frequencies: npt.NDArray[np.float64]
    maximum_modes: int
    sectors: list[SnapRdSector]
    source_depth: float
    receiver_depths: npt.NDArray[np.float64]
    receiver_ranges: npt.NDArray[np.float64]
    array_tilt: float
    array_x: npt.NDArray[np.float64]
    array_y: npt.NDArray[np.float64]
    array_shape: npt.NDArray[np.float64]
    eof_coefficients: npt.NDArray[np.float64]
    eof_basis: EofBasis | None = None

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "SnapRdEnvironment":
        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("SNAPRD EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        return updated

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "SnapRdEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, value in zip(space.parameters, values):
            if spec.physical_index == 11:
                index = spec.layer_index - 1
                if not 0 <= index < updated.eof_coefficients.size:
                    raise IndexError("SNAPRD EOF coefficient is outside the model")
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
        sector_index = 0 if third_index is None else third_index - 1
        if physical == 8:
            self.source_depth = value
            return
        if physical == 9:
            self.receiver_ranges[0] = value
            return
        if physical == 15:
            self.receiver_depths += value - self.receiver_depths[0]
            return
        if physical == 19:
            self.array_tilt = value
            return
        if physical == 21:
            self.array_shape[layer] = value
            return
        if not 0 <= sector_index < len(self.sectors):
            raise IndexError("SNAPRD sector index is outside the model")
        sector = self.sectors[sector_index]
        if physical == 1:
            sector.water_depth = value
            sector.water_heights[-1] = value
        elif physical == 2:
            sector.water_speeds[layer] = value
        elif physical == 3:
            sector.sediment_speeds[layer] = value
        elif physical == 4:
            if not 0 <= layer_index < sector.attenuation.size:
                raise IndexError("SNAPRD attenuation index is outside the model")
            sector.attenuation[layer_index] = value
        elif physical == 5:
            sector.roughness[layer] = value
        elif physical == 6:
            sector.sediment_density = value
        elif physical == 12:
            sector.bottom_compressional_speed = value
        elif physical == 13:
            sector.bottom_shear_speed = value
        elif physical == 14:
            sector.bottom_density = value
        elif physical == 16:
            sector.water_heights[layer] = value
        elif physical == 17:
            sector.sediment_thickness = value
            if sector.sediment_heights.size:
                sector.sediment_heights[-1] = value
        elif physical == 18:
            sector.sediment_heights[layer] = value
        elif physical == 27:
            sector.length = value * 1000.0
        else:
            raise ValueError(f"unsupported SNAPRD physical parameter {physical}")


@dataclass(frozen=True)
class ParsedSnapRd:
    environment: SnapRdEnvironment
    next_record: int


def _sector_environment(
    environment: SnapRdEnvironment, sector: SnapRdSector
) -> SnapEnvironment:
    receiver_count = environment.receiver_depths.size
    return SnapEnvironment(
        options=environment.options,
        frequencies=environment.frequencies.copy(),
        maximum_modes=environment.maximum_modes,
        water_depth=sector.water_depth,
        roughness=sector.roughness.copy(),
        attenuation=sector.attenuation.copy(),
        water_heights=sector.water_heights.copy(),
        water_speeds=sector.water_speeds.copy(),
        sediment_thickness=sector.sediment_thickness,
        sediment_density=sector.sediment_density,
        sediment_heights=sector.sediment_heights.copy(),
        sediment_speeds=sector.sediment_speeds.copy(),
        sediment_profile_densities=(
            None
            if sector.sediment_profile_densities is None
            else sector.sediment_profile_densities.copy()
        ),
        sediment_profile_attenuations=(
            None
            if sector.sediment_profile_attenuations is None
            else sector.sediment_profile_attenuations.copy()
        ),
        bottom_density=sector.bottom_density,
        bottom_compressional_speed=sector.bottom_compressional_speed,
        bottom_shear_speed=sector.bottom_shear_speed,
        source_depths=np.asarray([environment.source_depth], dtype=np.float64),
        receiver_depths=environment.receiver_depths.copy(),
        receiver_ranges=environment.receiver_ranges.copy(),
        array_tilt=environment.array_tilt,
        receiver_range_offsets=np.zeros(receiver_count, dtype=np.float64),
        receiver_time_offsets=np.zeros(receiver_count, dtype=np.float64),
        array_x=environment.array_x.copy(),
        array_y=environment.array_y.copy(),
        array_shape=environment.array_shape.copy(),
        multiple_geometry=np.zeros(4, dtype=np.float64),
        grain_size=None,
        source_factors=np.ones(
            environment.frequencies.size, dtype=np.float64
        ),
        source_spectrum=np.zeros((0, 0), dtype=np.complex128),
        time_delay=0.0,
        error_variance=None,
        eof_coefficients=np.zeros(0, dtype=np.float64),
    )


def solve_snaprd_sector_modes(
    environment: SnapRdEnvironment,
    frequency: float,
    *,
    maximum_step: float = 0.5,
    scan_points: int | None = None,
) -> tuple[SnapModes, ...]:
    """Solve the endpoint mode set for every SNAPRD sector."""

    return tuple(
        solve_snap_modes(
            _sector_environment(environment, sector),
            frequency,
            maximum_step=maximum_step,
            scan_points=scan_points,
        )
        for sector in environment.sectors
    )


def snaprd_out_of_plane_geometry(
    environment: SnapRdEnvironment,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Apply SNAPRD's ``GEOM`` receiver-array transformation."""

    if not environment.sectors:
        raise ValueError("SNAPRD out-of-plane geometry requires a sector")
    return snap_out_of_plane_geometry(
        _sector_environment(environment, environment.sectors[0])
    )


def _snaprd_interval(
    environment: SnapRdEnvironment, range_value: float
) -> tuple[int, float, float]:
    if range_value <= 0.0:
        range_value = 1.0e-5
    lengths = np.asarray(
        [sector.length for sector in environment.sectors], dtype=np.float64
    )
    if np.any(lengths <= 0.0):
        raise ValueError("SNAPRD sector lengths must be positive")
    ends = np.cumsum(lengths)
    if range_value > ends[-1] + 1.0e-7:
        raise ValueError("SNAPRD receiver range exceeds the sector model")
    interval = min(
        int(np.searchsorted(ends, range_value, side="left")),
        len(environment.sectors) - 1,
    )
    start = 0.0 if interval == 0 else float(ends[interval - 1])
    return interval, start, float(range_value - start)


def _snaprd_integrals(
    environment: SnapRdEnvironment,
    modes: tuple[SnapModes, ...],
    interval: int,
    partial_range: float,
    count: int,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    float,
]:
    phase = np.zeros(count, dtype=np.float64)
    loss = np.zeros(count, dtype=np.float64)
    for index in range(interval):
        next_index = min(index + 1, len(modes) - 1)
        length = environment.sectors[index].length
        phase += (
            0.5
            * (
                modes[index].horizontal_wavenumbers[:count]
                + modes[next_index].horizontal_wavenumbers[:count]
            )
            * length
        )
        loss += (
            0.5
            * (
                modes[index].attenuation[:count]
                + modes[next_index].attenuation[:count]
            )
            * length
        )

    next_interval = min(interval + 1, len(modes) - 1)
    length = environment.sectors[interval].length
    fraction = partial_range / length
    current_wavenumber = (
        modes[interval].horizontal_wavenumbers[:count]
        + fraction
        * (
            modes[next_interval].horizontal_wavenumbers[:count]
            - modes[interval].horizontal_wavenumbers[:count]
        )
    )
    current_loss = (
        modes[interval].attenuation[:count]
        + fraction
        * (
            modes[next_interval].attenuation[:count]
            - modes[interval].attenuation[:count]
        )
    )
    phase += (
        0.5
        * (
            modes[interval].horizontal_wavenumbers[:count]
            + current_wavenumber
        )
        * partial_range
    )
    loss += (
        0.5
        * (
            modes[interval].attenuation[:count] + current_loss
        )
        * partial_range
    )
    return phase, loss, current_wavenumber, fraction


def snaprd_adiabatic_field(
    environment: SnapRdEnvironment,
    frequency: float,
    modes: tuple[SnapModes, ...] | None = None,
    *,
    historical_reversed_interpolation: bool = False,
) -> npt.NDArray[np.complex128]:
    """Port SNAPRD's ``TLRAN/COHRNT`` adiabatic sector field."""

    if modes is None:
        modes = solve_snaprd_sector_modes(environment, frequency)
    if len(modes) != len(environment.sectors):
        raise ValueError("SNAPRD mode and sector counts differ")
    if not modes or modes[0].count == 0:
        raise RuntimeError("SNAPRD found no source-sector modes")
    if len(modes) == 1 and modes[0].mode_policy != "legacy":
        from .snap import snap_modal_field
        return snap_modal_field(_sector_environment(environment, environment.sectors[0]), modes[0])
    if any(mode.mode_policy != "legacy" for mode in modes):
        raise ValueError("Physical complex modes currently require a single RI SNAPRD sector")
    source_modes = modes[0].amplitudes(
        np.asarray([environment.source_depth], dtype=np.float64)
    )[:, 0]
    response = np.zeros(
        (
            environment.receiver_depths.size,
            environment.receiver_ranges.size,
        ),
        dtype=np.complex128,
    )
    if environment.options.out_of_plane:
        receiver_depths, receiver_range_grid = (
            snaprd_out_of_plane_geometry(environment)
        )
    else:
        receiver_depths = environment.receiver_depths
        receiver_range_grid = np.broadcast_to(
            environment.receiver_ranges,
            response.shape,
        )
    for receiver_index, receiver_depth in enumerate(receiver_depths):
        tilt = 0.0
        if (
            not environment.options.out_of_plane
            and environment.options.tilted_array
            and response.shape[0] > 1
        ):
            tilt = (
                environment.array_tilt
                * receiver_index
                / (response.shape[0] - 1)
            )
        for range_index, base_range in enumerate(
            receiver_range_grid[receiver_index]
        ):
            range_value = max(float(base_range + tilt), 1.0e-5)
            interval, start, partial = _snaprd_interval(
                environment, range_value
            )
            next_interval = min(interval + 1, len(modes) - 1)
            count = min(
                mode.count for mode in modes[: next_interval + 1]
            )
            if count == 0:
                continue
            phase, integrated_loss, _, fraction = _snaprd_integrals(
                environment,
                modes,
                interval,
                partial,
                count,
            )
            current_depth = (
                environment.sectors[interval].water_depth
                + fraction
                * (
                    environment.sectors[next_interval].water_depth
                    - environment.sectors[interval].water_depth
                )
            )
            if receiver_depth > current_depth + 1.0e-9:
                raise ValueError(
                    "SNAPRD receiver lies below the local water column"
                )
            normalized_depth = receiver_depth / current_depth
            old_depth = (
                normalized_depth
                * environment.sectors[interval].water_depth
            )
            new_depth = (
                normalized_depth
                * environment.sectors[next_interval].water_depth
            )
            current_receiver = modes[interval].amplitudes(
                np.asarray([old_depth])
            )[:count, 0]
            next_receiver = modes[next_interval].amplitudes(
                np.asarray([new_depth])
            )[:count, 0]
            # Historical SAGA ``TLRAN`` passes ``XTS`` as ``XT1`` and ``XOLD`` as
            # ``XT2`` so ``COHRNT`` interpolates receiver mode shapes in reverse
            # between sector boundaries (``[Phys-H3]``). Default to physical
            # forward interpolation unless historical parity is explicitly
            # requested.
            if historical_reversed_interpolation:
                receiver_modes = next_receiver + fraction * (
                    current_receiver - next_receiver
                )
            else:
                receiver_modes = current_receiver + fraction * (
                    next_receiver - current_receiver
                )
            average_wavenumber = phase / range_value
            amplitude = (
                source_modes[:count]
                * receiver_modes
                / np.sqrt(average_wavenumber)
                * np.exp(-integrated_loss)
            )
            if environment.options.incoherent_modes:
                response[receiver_index, range_index] = (
                    np.sqrt(np.sum(amplitude**2))
                    * np.sqrt(2.0 * np.pi / range_value)
                )
            else:
                argument = phase - np.pi / 4.0
                response[receiver_index, range_index] = (
                    np.sum(amplitude * np.sin(argument))
                    + 1j * np.sum(amplitude * np.cos(argument))
                ) * np.sqrt(2.0 * np.pi / range_value)
    return response


class SnapRdForwardModel:
    """Adiabatic range-dependent normal-mode SNAPRD forward model."""

    name = "snaprd"

    def __init__(
        self, environment: SnapRdEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters
        self._initialized = False

    def initialize(self) -> None:
        if not self.environment.sectors:
            raise ValueError("SNAPRD requires at least one sector")
        if self.environment.frequencies.size < 1:
            raise ValueError("SNAPRD requires at least one frequency")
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
            result = np.empty(
                (
                    environment.frequencies.size,
                    environment.receiver_depths.size,
                    environment.receiver_ranges.size,
                ),
                dtype=np.complex128,
            )
            for frequency_index, frequency in enumerate(environment.frequencies):
                modes = solve_snaprd_sector_modes(environment, float(frequency))
                result[frequency_index] = snaprd_adiabatic_field(
                    environment, float(frequency), modes
                )
        except (ValueError, RuntimeError) as error:
            raise ForwardModelRejected(str(error)) from error
        if not np.all(np.isfinite(result)):
            raise ForwardModelRejected("SNAPRD produced a non-finite field")
        return result


def _values(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"SNAPRD input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"SNAPRD {label} requires {minimum} values")
    return values, cursor + 1


def _consume(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[npt.NDArray[np.float64], int]:
    collected: list[float] = []
    while len(collected) < count:
        values, cursor = _values(records, cursor, label)
        collected.extend(values)
    return np.asarray(collected[:count], dtype=np.float64), cursor


def _nint(value: float) -> int:
    return int(np.floor(value + 0.5))


def parse_snaprd_records(
    records: Sequence[str], common_options: LegacyOptions
) -> ParsedSnapRd:
    """Parse SNAPRD model records following the shared compatibility header."""

    if not records:
        raise LegacyInputError("SNAPRD model section is empty")
    cursor = 0
    try:
        numeric_fields(records[0])
        options = parse_snap_options("")
    except LegacyInputError:
        options = parse_snap_options(records[0])
        cursor = 1

    values, cursor = _values(records, cursor, "frequency count")
    signed_count = int(values[0])
    maximum_modes = int(values[1]) if len(values) >= 2 else 100
    if signed_count > 0:
        frequencies, cursor = _consume(
            records, cursor, signed_count, "frequencies"
        )
    else:
        values, cursor = _values(records, cursor, "frequency band", 3)
        delta, minimum, maximum = values[:3]
        first = max(1, _nint(minimum / delta)) + 1
        last = _nint(maximum / delta) + 1
        minimum = (first - 1) * delta
        frequencies = minimum + np.arange(last - first + 1) * delta

    values, cursor = _values(records, cursor, "sector count")
    sector_count = int(values[0])
    if sector_count < 1:
        raise LegacyInputError("SNAPRD sector count must be positive")
    sectors: list[SnapRdSector] = []
    for _ in range(sector_count):
        values, cursor = _values(records, cursor, "sector length")
        length = values[0] * 1000.0
        values, cursor = _values(records, cursor, "water header", 4)
        water_depth = values[0]
        roughness = np.asarray(values[1:3], dtype=np.float64)
        attenuation = np.zeros(4, dtype=np.float64)
        attenuation[0] = values[3]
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
        bottom_density, attenuation[2], bottom_p = values[:3]
        values, cursor = _values(records, cursor, "bottom S parameters", 2)
        attenuation[3], bottom_s = values[:2]
        sectors.append(
            SnapRdSector(
                length=length,
                water_depth=water_depth,
                roughness=roughness,
                attenuation=attenuation,
                water_heights=np.asarray(water_heights, dtype=np.float64),
                water_speeds=np.asarray(water_speeds, dtype=np.float64),
                sediment_thickness=sediment_thickness,
                sediment_density=sediment_density,
                sediment_heights=np.asarray(
                    sediment_heights, dtype=np.float64
                ),
                sediment_speeds=np.asarray(
                    sediment_speeds, dtype=np.float64
                ),
                bottom_density=bottom_density,
                bottom_compressional_speed=bottom_p,
                bottom_shear_speed=bottom_s,
            )
        )

    values, cursor = _values(records, cursor, "source depth")
    source_depth = values[0]
    values, cursor = _values(records, cursor, "receiver-depth grid", 3)
    first_depth, last_depth = values[:2]
    signed_depth_count = int(values[2])
    depth_count = abs(signed_depth_count)
    array_tilt = (
        values[3]
        if options.tilted_array and len(values) >= 4
        else 0.0
    )
    if signed_depth_count > 0:
        receiver_depths = np.linspace(
            first_depth, last_depth, depth_count, dtype=np.float64
        )
    else:
        receiver_depths, cursor = _consume(
            records, cursor, depth_count, "individual receiver depths"
        )

    array_x = np.zeros(depth_count, dtype=np.float64)
    array_y = np.zeros(depth_count, dtype=np.float64)
    array_shape = np.zeros(5, dtype=np.float64)
    if options.out_of_plane:
        if options.coordinate_mode >= 1:
            for index in range(depth_count):
                values, cursor = _values(
                    records, cursor, "array coordinate", 2
                )
                array_x[index], array_y[index] = values[:2]
        first_shape, cursor = _consume(records, cursor, 2, "array shape")
        second_shape, cursor = _consume(records, cursor, 3, "array shape")
        array_shape[:] = np.concatenate((first_shape, second_shape))
        if options.coordinate_mode == 0:
            receiver_depths = np.linspace(
                first_depth,
                first_depth + array_shape[0],
                depth_count,
                dtype=np.float64,
            )

    explicit_ranges = (
        common_options.iopt[2] in {1, 3, 4}
        or common_options.iopt[13] == 1
    )
    if explicit_ranges:
        values, cursor = _values(records, cursor, "range count")
        signed_range_count = int(values[0])
        range_count = abs(signed_range_count)
        if signed_range_count > 0:
            receiver_ranges, cursor = _consume(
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

    return ParsedSnapRd(
        environment=SnapRdEnvironment(
            options=options,
            frequencies=np.asarray(frequencies, dtype=np.float64),
            maximum_modes=maximum_modes,
            sectors=sectors,
            source_depth=source_depth,
            receiver_depths=receiver_depths,
            receiver_ranges=receiver_ranges,
            array_tilt=array_tilt,
            array_x=array_x,
            array_y=array_y,
            array_shape=array_shape,
            eof_coefficients=np.zeros(0, dtype=np.float64),
        ),
        next_record=cursor,
    )
