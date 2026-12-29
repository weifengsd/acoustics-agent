"""POPP normal-mode reverberation model.

The legacy implementation couples the PROLOS/OMODES normal-mode solver to
Ellis' group-velocity reverberation sum.  This module keeps that model-local
state and evaluates the same double-mode sum with the shared fluid
normal modes.
"""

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
    SnapOptions,
    SnapModes,
    _propagate_snap_state,
    _snap_layer_grid,
    solve_snap_modes,
)


@dataclass
class PoppBottomLayer:
    thickness: float
    density: float
    compressional_speed: float
    attenuation: float


@dataclass
class PoppEnvironment:
    water_depth: float
    water_density: float
    water_attenuation: npt.NDArray[np.float64]
    attenuation_depth_increment: float
    water_depths: npt.NDArray[np.float64]
    water_speeds: npt.NDArray[np.float64]
    bottom_shear_speed: float
    bottom_shear_attenuation: float
    bottom_layers: list[PoppBottomLayer]
    surface_roughness: float
    bottom_roughness: float
    frequencies: npt.NDArray[np.float64]
    source_depths: npt.NDArray[np.float64]
    receiver_depths: npt.NDArray[np.float64]
    computational_layers: int
    maximum_modes: int
    scattering_boundary: int
    pulse_length: float
    source_levels: npt.NDArray[np.float64]
    noise_levels: npt.NDArray[np.float64]
    lambert_levels: npt.NDArray[np.float64]
    lambert_power: float
    minimum_time: float
    maximum_time: float
    time_increment: float
    eof_coefficients: npt.NDArray[np.float64]
    eof_basis: EofBasis | None = None

    @property
    def times(self) -> npt.NDArray[np.float64]:
        count = int(
            np.floor(
                (self.maximum_time - self.minimum_time)
                / self.time_increment
                + 0.5
            )
        )
        return self.minimum_time + np.arange(count) * self.time_increment

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "PoppEnvironment":
        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("POPP EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        updated._apply_eof()
        return updated

    def _assign_physical(
        self, physical: int, layer_index: int, value: float
    ) -> None:
        layer = layer_index - 1
        if physical == 1:
            self.water_depth = value
            self.water_depths[-1] = value
        elif physical == 2:
            self.water_speeds[layer] = value
        elif physical == 3:
            self.bottom_layers[layer].compressional_speed = value
        elif physical == 4:
            self.bottom_layers[layer].attenuation = value
        elif physical == 5:
            self.bottom_layers[layer].thickness = value
        elif physical == 6:
            self.bottom_layers[layer].density = value
        elif physical == 8:
            self.source_depths[layer] = value
        elif physical == 15:
            self.receiver_depths += value - self.receiver_depths[0]
        elif physical == 16:
            self.water_depths[layer] = value
        elif physical == 17:
            self.lambert_levels[layer] = value
        elif physical == 18:
            self.lambert_power = value
        else:
            raise ValueError(f"unsupported POPP physical parameter {physical}")

    def _apply_eof(self) -> None:
        if self.eof_basis is None:
            return
        generated = self.eof_basis.evaluate(self.eof_coefficients)
        for target, value in zip(self.eof_basis.targets, generated):
            self._assign_physical(
                target.physical_index,
                target.layer_index,
                float(value),
            )

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "PoppEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, raw_value in zip(space.parameters, values):
            if spec.physical_index == 11:
                coefficient = spec.layer_index - 1
                if not 0 <= coefficient < updated.eof_coefficients.size:
                    raise IndexError("POPP EOF coefficient is outside the model")
                updated.eof_coefficients[coefficient] = float(raw_value)
            else:
                updated._assign_physical(
                    spec.physical_index,
                    spec.layer_index,
                    float(raw_value),
                )
        updated._apply_eof()
        return updated

    def as_snap(self, frequency: float) -> SnapEnvironment:
        if not self.bottom_layers:
            raise ValueError("POPP requires a bottom half-space")
        finite = [layer for layer in self.bottom_layers if layer.thickness > 0.0]
        halfspace = self.bottom_layers[-1]
        if halfspace.thickness > 0.0:
            raise ValueError("POPP bottom must end with a half-space layer")

        if finite:
            densities = np.asarray(
                [layer.density for layer in finite], dtype=np.float64
            )
            sediment_depths = [0.0]
            sediment_speeds = [finite[0].compressional_speed]
            sediment_densities = [finite[0].density]
            # POPP's ``ALPBOT`` is dB/(m kHz), whereas SNAP's modal-loss
            # interface is dB/wavelength.  Original ``poppinit`` converts
            # it to nepers/m as ``ALPBOT * frequency / DBNEP``; multiply by
            # c/1000 here so SNAP's later ``frequency / c / 8.68589``
            # conversion yields the same quantity.
            sediment_attenuations = [
                abs(finite[0].attenuation)
                * finite[0].compressional_speed
                / 1000.0
            ]
            depth = 0.0
            for index, layer in enumerate(finite):
                depth += layer.thickness
                sediment_depths.append(depth)
                sediment_speeds.append(layer.compressional_speed)
                sediment_densities.append(layer.density)
                sediment_attenuations.append(
                    abs(layer.attenuation)
                    * layer.compressional_speed
                    / 1000.0
                )
                if index + 1 < len(finite):
                    epsilon = min(1.0e-5, finite[index + 1].thickness * 1.0e-5)
                    sediment_depths.append(depth + epsilon)
                    sediment_speeds.append(
                        finite[index + 1].compressional_speed
                    )
                    sediment_densities.append(finite[index + 1].density)
                    sediment_attenuations.append(
                        abs(finite[index + 1].attenuation)
                        * finite[index + 1].compressional_speed
                        / 1000.0
                    )
            sediment_thickness = depth
            sediment_density = float(densities[0])
            sediment_loss = float(
                np.average(
                    [
                        abs(layer.attenuation)
                        * layer.compressional_speed
                        / 1000.0
                        for layer in finite
                    ],
                    weights=[layer.thickness for layer in finite],
                )
            )
        else:
            sediment_depths = [0.0, 1.0]
            sediment_speeds = [
                halfspace.compressional_speed,
                halfspace.compressional_speed,
            ]
            sediment_densities = [halfspace.density, halfspace.density]
            sediment_attenuations = [0.0, 0.0]
            sediment_thickness = 0.0
            sediment_density = halfspace.density
            sediment_loss = 0.0

        attenuation_code = float(self.water_attenuation[0])
        if attenuation_code in {-1.0, -2.0}:
            frequency_squared = (frequency / 1000.0) ** 2
            thorp_db_per_kyd = (
                0.1 * frequency_squared / (1.0 + frequency_squared)
                + 40.0 * frequency_squared / (4100.0 + frequency_squared)
            )
            if attenuation_code == -2.0:
                thorp_db_per_kyd += 0.003 + 2.75e-4 * frequency_squared
            nepers_per_m = (
                0.001
                / 0.9144
                * np.log(10.0)
                / 20.0
                * thorp_db_per_kyd
            )
            reference_speed = float(
                np.trapezoid(
                    self.water_speeds,
                    np.concatenate(
                        [
                            self.water_depths[:-1],
                            np.asarray([self.water_depth]),
                        ]
                    ),
                )
                / self.water_depth
            )
            water_loss = (
                nepers_per_m * reference_speed * 8.68589 / frequency
            )
        else:
            water_loss = float(np.mean(np.abs(self.water_attenuation)))
        if water_loss == 0.0:
            water_loss = 1.0e-30
        return SnapEnvironment(
            options=SnapOptions(source=""),
            frequencies=np.asarray([frequency], dtype=np.float64),
            maximum_modes=self.maximum_modes,
            water_depth=self.water_depth,
            roughness=np.asarray(
                [self.surface_roughness, self.bottom_roughness],
                dtype=np.float64,
            ),
            attenuation=np.asarray(
                [
                    water_loss,
                    sediment_loss,
                    abs(halfspace.attenuation)
                    * halfspace.compressional_speed
                    / 1000.0,
                    abs(self.bottom_shear_attenuation),
                ],
                dtype=np.float64,
            ),
            water_heights=self.water_depths.copy(),
            water_speeds=self.water_speeds.copy(),
            sediment_thickness=sediment_thickness,
            sediment_density=sediment_density,
            sediment_heights=np.asarray(
                sediment_depths, dtype=np.float64
            ),
            sediment_speeds=np.asarray(
                sediment_speeds, dtype=np.float64
            ),
            sediment_profile_densities=np.asarray(
                sediment_densities, dtype=np.float64
            ),
            sediment_profile_attenuations=np.asarray(
                sediment_attenuations, dtype=np.float64
            ),
            bottom_density=halfspace.density,
            bottom_compressional_speed=halfspace.compressional_speed,
            # POPP's legacy PROLOS/OMODES call has no shear arguments.
            # Its input help explicitly marks the shear pair as unimplemented,
            # so retain the original compressional-only behavior here.
            bottom_shear_speed=0.0,
            source_depths=self.source_depths.copy(),
            receiver_depths=self.receiver_depths.copy(),
            receiver_ranges=np.asarray([1.0], dtype=np.float64),
            array_tilt=0.0,
            receiver_range_offsets=np.zeros(
                self.receiver_depths.size, dtype=np.float64
            ),
            receiver_time_offsets=np.zeros(
                self.receiver_depths.size, dtype=np.float64
            ),
            array_x=np.zeros(self.receiver_depths.size, dtype=np.float64),
            array_y=np.zeros(self.receiver_depths.size, dtype=np.float64),
            array_shape=np.zeros(5, dtype=np.float64),
            multiple_geometry=np.zeros(0, dtype=np.float64),
            grain_size=None,
            source_factors=np.ones(
                self.source_depths.size, dtype=np.float64
            ),
            source_spectrum=np.zeros((0, 0), dtype=np.complex128),
            time_delay=0.0,
            error_variance=None,
            eof_coefficients=np.zeros(0, dtype=np.float64),
        )


@dataclass(frozen=True)
class ParsedPopp:
    environment: PoppEnvironment
    next_record: int


def _record(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"POPP input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"POPP {label} requires {minimum} values")
    return values, cursor + 1


def _consume(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[npt.NDArray[np.float64], int]:
    values: list[float] = []
    while len(values) < count:
        record, cursor = _record(records, cursor, label)
        values.extend(record)
    return np.asarray(values[:count], dtype=np.float64), cursor


def parse_popp_records(
    records: Sequence[str], common_options: LegacyOptions
) -> ParsedPopp:
    """Parse POPP records following the shared compatibility run header."""

    del common_options
    cursor = 0
    values, cursor = _record(records, cursor, "water header", 3)
    water_depth, water_density, attenuation_flag = values[:3]
    attenuation_count = int(attenuation_flag)
    if (
        float(attenuation_count) != attenuation_flag
        or attenuation_flag == 0.0
    ):
        attenuation_increment = 1.0
        water_attenuation = np.asarray(
            [attenuation_flag], dtype=np.float64
        )
    elif attenuation_count > 0:
        values, cursor = _record(
            records, cursor, "water attenuation profile", 2
        )
        attenuation_increment = values[0]
        water_attenuation, cursor = (
            np.asarray(values[1:1 + attenuation_count], dtype=np.float64),
            cursor,
        )
        if water_attenuation.size < attenuation_count:
            missing, cursor = _consume(
                records,
                cursor,
                attenuation_count - water_attenuation.size,
                "water attenuation profile",
            )
            water_attenuation = np.concatenate(
                [water_attenuation, missing]
            )
    else:
        attenuation_increment = 1.0
        water_attenuation = np.asarray(
            [attenuation_flag], dtype=np.float64
        )

    water_depths: list[float] = []
    water_speeds: list[float] = []
    while True:
        values, cursor = _record(records, cursor, "water profile", 2)
        if values[1] <= 0.0:
            break
        water_depths.append(values[0])
        water_speeds.append(values[1])
    if len(water_depths) < 2:
        raise LegacyInputError("POPP water profile requires at least two points")

    values, cursor = _record(records, cursor, "bottom shear", 2)
    bottom_shear_speed, bottom_shear_attenuation = values[:2]
    bottom_layers: list[PoppBottomLayer] = []
    while True:
        values, cursor = _record(records, cursor, "bottom layer", 4)
        layer = PoppBottomLayer(*map(float, values[:4]))
        bottom_layers.append(layer)
        if layer.thickness <= 0.0:
            break
    values, cursor = _record(records, cursor, "roughness", 2)
    surface_roughness, bottom_roughness = values[:2]

    values, cursor = _record(records, cursor, "frequency count")
    frequency_count = int(values[0])
    initial_frequency_values = values[1:]
    if len(initial_frequency_values) >= frequency_count:
        frequencies = np.asarray(
            initial_frequency_values[:frequency_count], dtype=np.float64
        )
    else:
        remainder, cursor = _consume(
            records,
            cursor,
            frequency_count - len(initial_frequency_values),
            "frequencies",
        )
        frequencies = np.concatenate(
            [
                np.asarray(initial_frequency_values, dtype=np.float64),
                remainder,
            ]
        )

    values, cursor = _record(records, cursor, "source depths")
    source_count = int(values[0])
    source_depths = np.asarray(values[1:1 + source_count], dtype=np.float64)
    if source_depths.size < source_count:
        remainder, cursor = _consume(
            records,
            cursor,
            source_count - source_depths.size,
            "source depths",
        )
        source_depths = np.concatenate([source_depths, remainder])
    values, cursor = _record(records, cursor, "receiver depths")
    receiver_count = int(values[0])
    receiver_depths = np.asarray(
        values[1:1 + receiver_count], dtype=np.float64
    )
    if receiver_depths.size < receiver_count:
        remainder, cursor = _consume(
            records,
            cursor,
            receiver_count - receiver_depths.size,
            "receiver depths",
        )
        receiver_depths = np.concatenate([receiver_depths, remainder])

    values, cursor = _record(records, cursor, "mode controls", 2)
    computational_layers = int(values[0])
    maximum_modes = int(values[1])
    if computational_layers <= 0:
        computational_layers = 251
    if maximum_modes <= 0:
        maximum_modes = 500
    values, cursor = _record(records, cursor, "scattering boundary")
    scattering_boundary = int(values[0])
    values, cursor = _record(records, cursor, "pulse length")
    pulse_length = values[0]
    source_db, cursor = _consume(
        records, cursor, frequency_count, "source levels"
    )
    noise_db, cursor = _consume(
        records, cursor, frequency_count, "noise levels"
    )
    lambert_levels, cursor = _consume(
        records, cursor, frequency_count, "Lambert levels"
    )
    values, cursor = _record(records, cursor, "Lambert power")
    lambert_power = values[0]
    time_values: list[float] = []
    while len(time_values) < 3:
        values, cursor = _record(records, cursor, "time grid")
        time_values.extend(values)
    minimum_time, maximum_time, time_increment = time_values[:3]
    if time_increment <= 0.0 or maximum_time <= minimum_time:
        raise LegacyInputError("POPP time grid must increase")

    environment = PoppEnvironment(
        water_depth=water_depth,
        water_density=water_density,
        water_attenuation=water_attenuation,
        attenuation_depth_increment=attenuation_increment,
        water_depths=np.asarray(water_depths, dtype=np.float64),
        water_speeds=np.asarray(water_speeds, dtype=np.float64),
        bottom_shear_speed=bottom_shear_speed,
        bottom_shear_attenuation=bottom_shear_attenuation,
        bottom_layers=bottom_layers,
        surface_roughness=surface_roughness,
        bottom_roughness=bottom_roughness,
        frequencies=frequencies,
        source_depths=source_depths,
        receiver_depths=receiver_depths,
        computational_layers=computational_layers,
        maximum_modes=maximum_modes,
        scattering_boundary=scattering_boundary,
        pulse_length=pulse_length,
        source_levels=10.0 ** (source_db / 10.0),
        noise_levels=10.0 ** (noise_db / 10.0),
        lambert_levels=lambert_levels,
        lambert_power=lambert_power,
        minimum_time=minimum_time,
        maximum_time=maximum_time,
        time_increment=time_increment,
        eof_coefficients=np.zeros(0, dtype=np.float64),
    )
    return ParsedPopp(environment=environment, next_record=cursor)


def _modes_with_group_velocity(
    environment: SnapEnvironment, frequency: float
) -> tuple[SnapModes, npt.NDArray[np.float64]]:
    center = solve_snap_modes(environment, frequency)
    delta = max(0.02, frequency * 1.0e-4)
    lower = solve_snap_modes(environment, frequency - delta)
    upper = solve_snap_modes(environment, frequency + delta)
    count = min(center.count, lower.count, upper.count)
    if count == 0:
        return center, np.zeros(0, dtype=np.float64)
    dk_df = (
        upper.horizontal_wavenumbers[:count]
        - lower.horizontal_wavenumbers[:count]
    ) / (2.0 * delta)
    group = 2.0 * np.pi / dk_df
    valid = np.isfinite(group) & (group > 0.0)
    fallback = (
        2.0
        * np.pi
        * frequency
        / center.horizontal_wavenumbers[:count]
    )
    group[~valid] = fallback[~valid]
    trimmed = SnapModes(
        frequency=center.frequency,
        horizontal_wavenumbers=center.horizontal_wavenumbers[:count],
        attenuation=center.attenuation[:count],
        water_depths=center.water_depths,
        mode_shapes=center.mode_shapes[:count],
    )
    return trimmed, group


def popp_scattering_boundary_envelope(
    modes: SnapModes,
    *,
    water_density: float,
    scattering_boundary: int,
    boundary_sound_speed: float,
    snap_environment: SnapEnvironment | None = None,
) -> npt.NDArray[np.float64]:
    """Return POPP/OMODES' scattering-boundary ``AMPL`` factor.

    The POPP driver does not use the pressure eigenfunction at its selected
    scattering boundary directly.  ``OMODES:OUTPUT`` stores the smoother
    WKB-like envelope

    ``sqrt(phi**2 + (rho_water * dphi/dz / gamma)**2)``,

    where ``gamma`` is the local vertical wavenumber.  When the corresponding
    SNAP environment is supplied, the derivative is transported exactly on
    that water grid and scaled to the normalized mode shape; a second-order
    endpoint difference remains available for standalone diagnostics.
    At a vertical-wavenumber branch point the legacy output falls back to the
    finite pressure term; retaining that limit avoids inventing an infinite
    amplitude in a diagnostic calculation.

    The production reverberation sum uses this same primitive, so the
    ``UN``/``AMPL`` normalization chain stays coupled to the modal
    solution.
    """

    return _popp_scattering_boundary_envelope_with_speed(
        modes,
        water_density=water_density,
        scattering_boundary=scattering_boundary,
        boundary_sound_speed=boundary_sound_speed,
        snap_environment=snap_environment,
    )


def _popp_scattering_boundary_envelope_with_speed(
    modes: SnapModes,
    *,
    water_density: float,
    scattering_boundary: int,
    boundary_sound_speed: float,
    snap_environment: SnapEnvironment | None,
) -> npt.NDArray[np.float64]:
    """Evaluate :func:`popp_scattering_boundary_envelope` with model speed."""

    if scattering_boundary not in {1, 2}:
        raise ValueError("POPP scattering boundary must be 1 or 2")
    if not np.isfinite(water_density) or water_density <= 0.0:
        raise ValueError("POPP water density must be positive")
    if not np.isfinite(boundary_sound_speed) or boundary_sound_speed <= 0.0:
        raise ValueError("POPP boundary sound speed must be positive")
    depths = np.asarray(modes.water_depths, dtype=np.float64)
    shapes = np.asarray(modes.mode_shapes, dtype=np.float64)
    if depths.ndim != 1 or depths.size < 3 or np.any(np.diff(depths) <= 0.0):
        raise ValueError("POPP boundary envelope needs three increasing water samples")
    if shapes.ndim != 2 or shapes.shape[1] != depths.size:
        raise ValueError("POPP mode shapes do not match the water grid")
    wavenumbers = np.asarray(modes.horizontal_wavenumbers, dtype=np.float64)
    if wavenumbers.shape != (shapes.shape[0],) or np.any(wavenumbers <= 0.0):
        raise ValueError("POPP boundary envelope needs positive mode wavenumbers")
    if snap_environment is not None:
        if not np.isclose(
            float(snap_environment.water_depth), float(depths[-1]),
            rtol=0.0,
            atol=1.0e-8,
        ):
            raise ValueError("POPP envelope environment does not match mode depths")
        grid = _snap_layer_grid(snap_environment, maximum_step=0.5)
        if grid.water_layer_count + 1 != depths.size or not np.allclose(
            grid.boundaries[: grid.water_layer_count + 1], depths,
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError("POPP envelope environment does not match mode grid")
        pressure = np.zeros(wavenumbers.shape, dtype=np.complex128)
        flux = np.ones(wavenumbers.shape, dtype=np.complex128)
        omega = 2.0 * np.pi * float(modes.frequency)
        if scattering_boundary == 1:
            # At the pressure-release surface the propagated pressure is
            # needed only to scale SNAP's normalized mode shape.  OMODES'
            # ``WORK(1,2)`` is the derivative at the *starting* endpoint,
            # whose flux is the unit initial condition, not the flux after
            # crossing the first sampled water layer.
            pressure, flux = _propagate_snap_state(
                pressure,
                flux,
                wavenumbers,
                omega=omega,
                speed=float(grid.speeds[0]),
                density=float(grid.densities[0]),
                thickness=float(grid.thicknesses[0]),
            )
            if np.any(np.abs(np.real(pressure)) <= np.finfo(np.float64).eps):
                raise RuntimeError("POPP envelope encountered a zero normalizer")
            scale = shapes[:, 1] / np.real(pressure)
            pressure = shapes[:, 0]
            derivative = float(grid.densities[0]) * scale
        else:
            for index in range(grid.water_layer_count):
                pressure, flux = _propagate_snap_state(
                    pressure,
                    flux,
                    wavenumbers,
                    omega=omega,
                    speed=float(grid.speeds[index]),
                    density=float(grid.densities[index]),
                    thickness=float(grid.thicknesses[index]),
                )
            if np.any(np.abs(np.real(pressure)) <= np.finfo(np.float64).eps):
                raise RuntimeError("POPP envelope encountered a zero normalizer")
            scale = shapes[:, -1] / np.real(pressure)
            pressure = shapes[:, -1]
            derivative = np.real(
                flux * float(grid.densities[grid.water_layer_count - 1]) * scale
            )
    elif scattering_boundary == 1:
        spacing = float(depths[1] - depths[0])
        pressure = shapes[:, 0]
        derivative = (
            -3.0 * shapes[:, 0] + 4.0 * shapes[:, 1] - shapes[:, 2]
        ) / (2.0 * spacing)
    else:
        spacing = float(depths[-1] - depths[-2])
        pressure = shapes[:, -1]
        derivative = (
            3.0 * shapes[:, -1] - 4.0 * shapes[:, -2] + shapes[:, -3]
        ) / (2.0 * spacing)
    vertical_squared = (
        (2.0 * np.pi * float(modes.frequency) / boundary_sound_speed) ** 2
        - wavenumbers**2
    )
    # OMODES defines ``G1 = sqrt(abs(CI-Q))``.  Its endpoint envelope is
    # therefore continued through both propagating and evanescent local
    # vertical wavenumbers; only the exact branch point uses the finite
    # pressure limit below.
    vertical = np.sqrt(np.abs(vertical_squared))
    envelope = np.abs(pressure).astype(np.float64, copy=True)
    regular = vertical > np.sqrt(np.finfo(np.float64).eps) * max(
        1.0, float(np.max(np.abs(wavenumbers)))
    )
    envelope[regular] = np.hypot(
        pressure[regular],
        water_density * derivative[regular] / vertical[regular],
    )
    return envelope


def popp_reverberation(environment: PoppEnvironment) -> npt.NDArray[np.float64]:
    """Evaluate the POPP group-velocity reverberation curves in dB."""

    times = environment.times
    response = np.empty(
        (
            environment.frequencies.size,
            environment.receiver_depths.size,
            times.size,
        ),
        dtype=np.float64,
    )
    for frequency_index, frequency in enumerate(environment.frequencies):
        snap = environment.as_snap(float(frequency))
        modes, group = _modes_with_group_velocity(snap, float(frequency))
        if modes.count == 0:
            raise RuntimeError(f"POPP found no modes at {frequency:g} Hz")
        omega = 2.0 * np.pi * frequency
        boundary_speed = (
            snap.water_speeds[0]
            if environment.scattering_boundary == 1
            else snap.water_speeds[-1]
        )
        source_mode = modes.amplitudes(
            np.asarray([environment.source_depths[0]])
        )[:, 0]
        receiver_mode = modes.amplitudes(environment.receiver_depths)
        boundary_mode = popp_scattering_boundary_envelope(
            modes,
            water_density=environment.water_density,
            scattering_boundary=environment.scattering_boundary,
            boundary_sound_speed=boundary_speed,
            snap_environment=snap,
        )
        wavenumber = modes.horizontal_wavenumbers
        phase_velocity = omega / wavenumber
        propagating = phase_velocity > boundary_speed
        sine = np.sqrt(
            np.maximum(
                0.0,
                1.0 - (boundary_speed / phase_velocity) ** 2,
            )
        )
        source_factor = (
            source_mode * boundary_mode / np.sqrt(wavenumber)
        )
        scattering_amplitude = np.sqrt(
            10.0 ** (environment.lambert_levels[frequency_index] / 10.0)
        )
        time_range = times - 0.5 * environment.pulse_length
        reciprocal_group = 1.0 / group
        denominator = (
            reciprocal_group[:, None] + reciprocal_group[None, :]
        )
        bistatic_range = time_range[:, None, None] / denominator[None, :, :]
        velocity = omega / (
            wavenumber[:, None] + wavenumber[None, :]
        )
        angular = scattering_amplitude * (
            sine[:, None] * sine[None, :]
        ) ** (environment.lambert_power / 2.0)
        decay_rate = modes.attenuation[:, None] + modes.attenuation[None, :]
        valid_pair = propagating[:, None] & propagating[None, :]
        for receiver_index in range(environment.receiver_depths.size):
            receiver_factor = (
                receiver_mode[:, receiver_index]
                * boundary_mode
                / np.sqrt(wavenumber)
            )
            modal = (
                source_factor[:, None]
                * receiver_factor[None, :]
                * angular
            ) ** 2
            values = np.full(times.size, 1.0e-38, dtype=np.float64)
            positive = time_range > 0.0
            if np.any(positive):
                ranges = bistatic_range[positive]
                terms = (
                    modal[None, :, :]
                    / ranges
                    * velocity[None, :, :]
                    * np.exp(-2.0 * ranges * decay_rate[None, :, :])
                )
                terms[:, ~valid_pair] = 0.0
                values[positive] += np.sum(terms, axis=(1, 2))
            values *= (
                environment.source_levels[frequency_index]
                / 16.0
                * (2.0 * np.pi) ** 3
                * environment.pulse_length
            )
            values += environment.noise_levels[frequency_index]
            response[frequency_index, receiver_index] = 10.0 * np.log10(
                values
            )
    return response


class PoppForwardModel:
    """Forward-model adapter for POPP reverberation curves."""

    def __init__(
        self, environment: PoppEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters

    def initialize(self) -> None:
        if self.environment.scattering_boundary not in {1, 2}:
            raise ValueError("POPP scattering boundary must be 1 or 2")
        if self.environment.source_depths.size < 1:
            raise ValueError("POPP requires at least one source depth")
        if np.any(self.environment.frequencies <= 0.0):
            raise ValueError("POPP frequencies must be positive")

    def predict(
        self, parameter_values: Sequence[float]
    ) -> npt.NDArray[np.float64]:
        try:
            updated = self.environment.with_parameters(
                self.parameters, parameter_values
            )
            result = popp_reverberation(updated)
        except (ValueError, RuntimeError) as error:
            raise ForwardModelRejected(str(error)) from error
        if not np.all(np.isfinite(result)):
            raise ForwardModelRejected("POPP produced a non-finite reverberation curve")
        return result
