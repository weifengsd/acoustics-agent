"""PROSIM/CPROSIM sector state built on the normal-mode kernel."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.options import LegacyOptions
from .legacy.parameters import ParameterSpace
from .base import ForwardModelRejected
from .snap import SnapOptions
from .snaprd import (
    SnapRdEnvironment,
    SnapRdSector,
)


@dataclass(frozen=True)
class ProsimOptions:
    source: str
    positive_gradients_only: bool = False
    vertical_tilt: bool = False
    horizontal_tilt: bool = False
    two_way: bool = False
    complex_plane: bool = False
    bottom_speed_constraint: bool = False


def parse_prosim_options(
    text: str, *, complex_plane: bool = False
) -> ProsimOptions:
    source = text.split("!", 1)[0].strip()
    vertical_tilt = "t" in source
    horizontal_tilt = complex_plane and "T" in source
    if vertical_tilt and horizontal_tilt:
        raise LegacyInputError(
            "CPROSIM cannot combine vertical and horizontal tilt"
        )
    return ProsimOptions(
        source=source,
        positive_gradients_only="p" in source,
        vertical_tilt=vertical_tilt,
        horizontal_tilt=horizontal_tilt,
        two_way=(not complex_plane and "T" in source),
        complex_plane=complex_plane,
        bottom_speed_constraint="z" in source,
    )


@dataclass
class ProsimEnvironment:
    options: ProsimOptions
    frequencies: npt.NDArray[np.float64]
    maximum_modes: int
    sectors: list[SnapRdSector]
    source_depth: float
    receiver_depths: npt.NDArray[np.float64]
    receiver_ranges: npt.NDArray[np.float64]
    array_tilt: float
    time_delay: float
    eof_coefficients: npt.NDArray[np.float64] | None = None
    eof_basis: EofBasis | None = None

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "ProsimEnvironment":
        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("PROSIM EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        updated._apply_eof()
        return updated

    def _assign_physical(
        self,
        physical: int,
        layer_index: int,
        third_index: int | None,
        value: float,
    ) -> None:
        point = layer_index - 1
        sector_index = (
            0 if third_index in {None, 0} else third_index - 1
        )
        if physical == 8:
            self.source_depth = value
            return
        if physical == 9:
            self.receiver_ranges += value - self.receiver_ranges[0]
            return
        if physical == 15:
            self.receiver_depths += value - self.receiver_depths[0]
            return
        if physical == 19:
            self.array_tilt = value
            return
        if physical == 20:
            self.time_delay = value
            return
        if self.options.complex_plane and physical == 21:
            self.array_tilt = value
            return
        if not 0 <= sector_index < len(self.sectors):
            raise IndexError("PROSIM sector index is outside the model")
        sector = self.sectors[sector_index]
        if physical == 1:
            sector.water_depth = value
            sector.water_heights[-1] = value
        elif physical == 2:
            sector.water_speeds[point] = value
        elif physical == 3:
            sector.sediment_speeds[point] = value
        elif physical == 4:
            if not 0 <= point < sector.attenuation.size:
                raise IndexError("PROSIM attenuation index is outside the model")
            sector.attenuation[point] = value
        elif physical == 6:
            sector.sediment_density = value
        elif physical == 12:
            sector.bottom_compressional_speed = value
        elif physical == 13:
            sector.bottom_shear_speed = value
        elif physical == 14:
            sector.bottom_density = value
        elif physical == 16:
            sector.water_heights[point] = value
        elif physical == 17:
            sector.sediment_thickness = value
            sector.sediment_heights[-1] = value
        elif physical == 18:
            sector.sediment_heights[point] = value
        elif physical == 21:
            sector.length = value
        elif physical == 22:
            if self.receiver_depths.size > 1:
                self.receiver_depths = (
                    self.receiver_depths[0]
                    + value * np.arange(self.receiver_depths.size)
                )
        else:
            raise ValueError(f"unsupported PROSIM physical parameter {physical}")

    def _apply_eof(self) -> None:
        if self.eof_basis is None or self.eof_coefficients is None:
            return
        generated = self.eof_basis.evaluate(self.eof_coefficients)
        for target, value in zip(self.eof_basis.targets, generated):
            self._assign_physical(
                target.physical_index,
                target.layer_index,
                target.third_index,
                float(value),
            )

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "ProsimEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, raw_value in zip(space.parameters, values):
            value = float(raw_value)
            if spec.physical_index == 11:
                coefficient = spec.layer_index - 1
                if (
                    updated.eof_coefficients is None
                    or not 0 <= coefficient < updated.eof_coefficients.size
                ):
                    raise IndexError("PROSIM EOF coefficient is outside the model")
                updated.eof_coefficients[coefficient] = value
            else:
                updated._assign_physical(
                    spec.physical_index,
                    spec.layer_index,
                    spec.third_index,
                    value,
                )
        updated._apply_eof()
        return updated

    def validate_legacy_constraints(self) -> None:
        """Apply PROSIM/CPROSIM's pre-forward ``p`` and ``z`` filters."""

        if self.options.positive_gradients_only:
            for sector in self.sectors:
                if sector.sediment_thickness == 0.0:
                    continue
                if sector.sediment_density > sector.bottom_density:
                    raise ForwardModelRejected(
                        "PROSIM rejected model: sediment density exceeds "
                        "bottom density"
                    )
                if np.any(np.diff(sector.sediment_speeds) < 0.0):
                    raise ForwardModelRejected(
                        "PROSIM rejected model: sediment sound speed has a "
                        "negative gradient"
                    )
                if (
                    sector.sediment_speeds.size
                    and sector.sediment_speeds[-1]
                    > sector.bottom_compressional_speed
                ):
                    raise ForwardModelRejected(
                        "PROSIM rejected model: terminal sediment sound "
                        "speed exceeds bottom sound speed"
                    )
        if self.options.bottom_speed_constraint:
            if any(
                sector.bottom_compressional_speed < 1530.0
                for sector in self.sectors
            ):
                raise ForwardModelRejected(
                    "PROSIM rejected model: bottom sound speed is below "
                    "1530 m/s"
                )

    def as_snaprd(self) -> SnapRdEnvironment:
        tilted = self.options.vertical_tilt
        sectors = deepcopy(self.sectors)
        # Both original environment readers (``prosim/tenv_read_tilt`` and
        # ``cprosim/tenv_read_pro``) assign zero to the P--SV fields for every
        # finite sediment layer and the final half-space.  The legacy input
        # still carries the two bottom-S values, but PROSIM never propagates
        # them into its modal calculation.  Preserve that compatibility here
        # rather than letting SNAPRD add a smooth-elastic conversion loss
        # which the original forward models do not have.
        for sector in sectors:
            sector.bottom_shear_speed = 0.0
            sector.attenuation[3] = 0.0
        return SnapRdEnvironment(
            options=SnapOptions(
                source="t" if tilted else "",
                tilted_array=tilted,
            ),
            frequencies=self.frequencies.copy(),
            maximum_modes=self.maximum_modes,
            sectors=sectors,
            source_depth=self.source_depth,
            receiver_depths=self.receiver_depths.copy(),
            receiver_ranges=self.receiver_ranges.copy(),
            array_tilt=self.array_tilt if tilted else 0.0,
            array_x=np.zeros(self.receiver_depths.size, dtype=np.float64),
            array_y=np.zeros(self.receiver_depths.size, dtype=np.float64),
            array_shape=np.zeros(5, dtype=np.float64),
            eof_coefficients=np.zeros(0, dtype=np.float64),
        )


def write_prosim_environment_trace(
    environment: ProsimEnvironment,
    path: str | Path,
    *,
    population: int = 0,
    forward_model: int = 0,
) -> Path:
    """Write the useful unit-90 environment ledger from PROSIM/CPROSIM.

    ``tenv_read_tilt.f`` and ``tenv_read_pro.f`` emit the resolved sector
    state when SAGA diagnostic output is enabled.  This exporter retains that
    auditable information without Fortran common blocks or implicit units.
    It deliberately writes the state after parameter/EOF mapping; callers
    should therefore pass :meth:`ProsimEnvironment.with_parameters` when a
    particular candidate must be captured.
    """

    if population < 0 or forward_model < 0:
        raise ValueError("PROSIM trace population and forward_model must be non-negative")
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    def values_line(values: Sequence[float]) -> str:
        return " ".join(f"{float(value):.9g}" for value in values) + "\n"

    lines = [
        f"Population: {population}  forward model: {forward_model}\n",
    ]
    for sector_number, sector in enumerate(environment.sectors, start=1):
        if sector.water_heights.size != sector.water_speeds.size:
            raise ValueError("PROSIM trace requires matching water profile arrays")
        if sector.sediment_heights.size != sector.sediment_speeds.size:
            raise ValueError("PROSIM trace requires matching sediment profile arrays")
        if np.any(np.diff(sector.water_heights) < 0.0):
            raise ValueError("PROSIM trace requires increasing water heights")
        if np.any(np.diff(sector.sediment_heights) < 0.0):
            raise ValueError("PROSIM trace requires increasing sediment heights")
        lines.extend(
            [
                f"***** SECTOR NO {sector_number}\n",
                "First layer (top)\n",
                values_line((343.0, 0.0, 1.21e-3, 0.0, 0.0)),
                values_line((343.0, 0.0, 1.21e-3, 0.0, 0.0)),
                "\n",
                "Water column\n",
            ]
        )
        for depth, speed in zip(sector.water_heights, sector.water_speeds):
            lines.append(values_line((depth, speed)))

        if sector.sediment_heights.size >= 2:
            lines.extend(["\n", "Sediment\n"])
            attenuation = float(sector.attenuation[1])
            for index in range(sector.sediment_heights.size - 1):
                thickness = float(
                    sector.sediment_heights[index + 1]
                    - sector.sediment_heights[index]
                )
                start = float(sector.sediment_speeds[index])
                end = float(sector.sediment_speeds[index + 1])
                profile_start = (start, 0.0, sector.sediment_density, attenuation, 0.0)
                profile_end = (end, 0.0, sector.sediment_density, attenuation, 0.0)
                lines.append(values_line((thickness, *profile_start)))
                lines.append(values_line((thickness, *profile_end)))

        bottom = (
            sector.bottom_compressional_speed,
            0.0,
            sector.bottom_density,
            float(sector.attenuation[2]),
            0.0,
        )
        lines.extend(
            [
                "\n",
                "Sub-bottom\n",
                values_line(bottom),
                values_line(bottom),
                "\n",
                f" First ranges: {float(environment.receiver_ranges[0]):.9g}\n",
                f" Source depth {environment.source_depth:.9g}\n",
                f" First receiver depth {float(environment.receiver_depths[0]):.9g}\n",
                "\n",
                f" Tilt of array: {environment.array_tilt:.9g}\n",
                "\n",
            ]
        )
    destination.write_text("".join(lines), encoding="utf-8")
    return destination


@dataclass(frozen=True)
class ParsedProsim:
    environment: ProsimEnvironment
    next_record: int


def _values(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"PROSIM input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"PROSIM {label} requires {minimum} values")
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


def parse_prosim_records(
    records: Sequence[str],
    common_options: LegacyOptions,
    *,
    complex_plane: bool = False,
) -> ParsedProsim:
    """Parse the common PROSIM/CPROSIM sector input."""

    if not records:
        raise LegacyInputError("PROSIM model section is empty")
    cursor = 0
    try:
        numeric_fields(records[0])
        options = parse_prosim_options("", complex_plane=complex_plane)
    except LegacyInputError:
        options = parse_prosim_options(
            records[cursor], complex_plane=complex_plane
        )
        cursor += 1
    values, cursor = _values(records, cursor, "frequency count")
    signed_frequency_count = int(values[0])
    time_delay = values[1] if len(values) >= 2 else 0.0
    if signed_frequency_count > 0:
        frequencies, cursor = _consume(
            records, cursor, signed_frequency_count, "frequencies"
        )
    else:
        values, cursor = _values(records, cursor, "frequency band", 3)
        step, minimum, maximum = values[:3]
        first = max(1, _nint(minimum / step)) + 1
        last = _nint(maximum / step) + 1
        minimum = (first - 1) * step
        frequencies = minimum + np.arange(last - first + 1) * step

    values, cursor = _values(records, cursor, "sector count")
    sector_count = int(values[0])
    if sector_count < 1:
        raise LegacyInputError("PROSIM sector count must be positive")
    values, cursor = _values(records, cursor, "mode controls", 3)
    requested_maximum = int(values[1])
    maximum_modes = requested_maximum if requested_maximum > 0 else 500
    sectors: list[SnapRdSector] = []
    previous_end = 0.0
    for _ in range(sector_count):
        values, cursor = _values(records, cursor, "water header", 4)
        water_depth = values[0]
        sector_end = values[3] * 1000.0
        sector_length = sector_end - previous_end
        previous_end = sector_end
        water_heights: list[float] = []
        water_speeds: list[float] = []
        while True:
            values, cursor = _values(records, cursor, "water profile", 2)
            water_heights.append(values[0])
            water_speeds.append(values[1])
            if values[0] == water_depth:
                break
        values, cursor = _values(records, cursor, "sediment header", 3)
        sediment_thickness, sediment_density, sediment_loss = values[:3]
        sediment_heights: list[float] = []
        sediment_speeds: list[float] = []
        if sediment_thickness > 0.0:
            while True:
                values, cursor = _values(
                    records, cursor, "sediment profile", 2
                )
                sediment_heights.append(values[0])
                sediment_speeds.append(values[1])
                if values[0] == sediment_thickness:
                    break
        values, cursor = _values(records, cursor, "bottom P parameters", 3)
        bottom_density, bottom_loss, bottom_speed = values[:3]
        values, cursor = _values(records, cursor, "bottom S parameters", 2)
        shear_loss, shear_speed = values[:2]
        sectors.append(
            SnapRdSector(
                length=sector_length,
                water_depth=water_depth,
                roughness=np.zeros(2, dtype=np.float64),
                attenuation=np.asarray(
                    [1.0e-30, sediment_loss, bottom_loss, shear_loss],
                    dtype=np.float64,
                ),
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
                bottom_compressional_speed=bottom_speed,
                bottom_shear_speed=shear_speed,
            )
        )

    # The distributed CPROSIM near-field comparison file carries a complete
    # ORCA-style environment immediately after the equivalent PROSIM sector.
    # The legacy CPROSIM reader skips that compatibility block in this case.
    if complex_plane and cursor + 2 < len(records):
        candidate = numeric_fields(records[cursor])
        following = numeric_fields(records[cursor + 1])
        if (
            len(candidate) == 1
            and int(candidate[0]) >= 2
            and len(following) >= 2
            and following[0] == 0.0
        ):
            water_count = int(candidate[0])
            cursor += 1 + water_count
            values, cursor = _values(
                records, cursor, "compatibility bottom-layer count"
            )
            bottom_count = int(values[0])
            cursor += bottom_count
            _, cursor = _values(
                records, cursor, "compatibility lower half-space", 5
            )

    values, cursor = _values(records, cursor, "source depth")
    source_depth = values[0]
    values, cursor = _values(records, cursor, "receiver grid", 3)
    first_depth, last_depth = values[:2]
    signed_depth_count = int(values[2])
    depth_count = abs(signed_depth_count)
    if depth_count == 0:
        raise LegacyInputError("PROSIM receiver-depth count cannot be zero")
    array_tilt = (
        values[3]
        if (
            options.vertical_tilt or options.horizontal_tilt
        )
        and len(values) >= 4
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
    return ParsedProsim(
        environment=ProsimEnvironment(
            options=options,
            frequencies=np.asarray(frequencies, dtype=np.float64),
            maximum_modes=maximum_modes,
            sectors=sectors,
            source_depth=source_depth,
            receiver_depths=receiver_depths,
            receiver_ranges=receiver_ranges,
            array_tilt=array_tilt,
            time_delay=time_delay,
        ),
        next_record=cursor,
    )


class ProsimForwardModel:
    """Fluid adiabatic PROSIM/CPROSIM forward model."""

    name = "prosim"

    def __init__(
        self, environment: ProsimEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters

    def initialize(self) -> None:
        if not self.environment.sectors:
            raise ValueError("PROSIM requires at least one sector")
        if (
            self.environment.options.horizontal_tilt
            and self.environment.receiver_depths.size != 1
        ):
            raise ValueError(
                "CPROSIM horizontal tilt requires one base receiver depth"
            )

    def predict(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        environment = self.environment.with_parameters(
            self.parameters, parameters
        )
        environment.validate_legacy_constraints()
        # Parameters have already been applied to explicit PROSIM state.
        result = np.empty(
            (
                environment.frequencies.size,
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
            dtype=np.complex128,
        )
        sector_environment = environment.as_snaprd()
        from .snaprd import snaprd_adiabatic_field, solve_snaprd_sector_modes

        if environment.options.horizontal_tilt:
            paired_depths = (
                environment.receiver_depths[0]
                + environment.array_tilt
                * np.arange(
                    environment.receiver_ranges.size,
                    dtype=np.float64,
                )
                / max(1, environment.receiver_ranges.size - 1)
            )
            sector_environment.receiver_depths = paired_depths
            sector_environment.array_x = np.zeros(
                paired_depths.size, dtype=np.float64
            )
            sector_environment.array_y = np.zeros(
                paired_depths.size, dtype=np.float64
            )
        for index, frequency in enumerate(environment.frequencies):
            modes = solve_snaprd_sector_modes(
                sector_environment, float(frequency)
            )
            field = snaprd_adiabatic_field(
                sector_environment, float(frequency), modes
            )
            if environment.options.horizontal_tilt:
                result[index, 0] = np.diag(field)
            else:
                result[index] = field
            if environment.options.two_way:
                # The compatibility export convention emits -CONJG(TF**2).
                # one-way convention is RESPONSE=-CONJG(TF), so the same
                # observable operation is exactly -RESPONSE**2.
                result[index] = -(result[index] ** 2)
            if environment.time_delay != 0.0:
                result[index] *= np.exp(
                    1j
                    * 2.0
                    * np.pi
                    * float(frequency)
                    * environment.time_delay
                )
        return result
